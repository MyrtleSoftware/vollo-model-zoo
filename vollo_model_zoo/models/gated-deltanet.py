# /// script
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

import math
from contextlib import nullcontext
from typing import Literal, Optional

import torch
import torch.nn.functional as F
import vollo_compiler
import vollo_torch
from beartype import beartype
from tabulate import tabulate
from torch import nn


class GatedDeltaNet(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: int | float = 2,
        head_dim: int = 256,
        num_heads: int = 6,
        num_v_heads: Optional[int] = None,
        use_gate: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        norm_eps: float = 1e-5,
        output_gate_activation: Literal["swish", "silu", "sigmoid"] = "swish",
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's Gated DeltaNet layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2412.06464

        Per value head, with a state S of shape [head_dim, head_v_dim]:

        ```
        q, k, v = silu(conv(W_q x)), silu(conv(W_k x)), silu(conv(W_v x))
        q, k    = l2norm(q) * head_dim**-0.5, l2norm(k)
        beta    = sigmoid(W_b x)
        g       = -exp(A_log) * softplus(W_a x + dt_bias)
        S       = exp(g) S
        S       = S + k (beta (v - S^T k))^T
        o       = RMSNorm(S^T q) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx` and `use_short_conv` are not ported.

        Args:
            hidden_size:            Dimension of the input and output.
            expand_v:               head_v_dim = head_dim * expand_v.
            head_dim:               Dimension of each query/key head.
            num_heads:              Number of query/key heads.
            num_v_heads:            Number of value heads, a multiple of
                                    `num_heads`. More value heads than
                                    query/key heads is Grouped Value Attention:
                                    value head `i` shares the query/key of head
                                    `i // (num_v_heads // num_heads)`.
            use_gate:               Gate the normalised output with
                                    `output_gate_activation(g_proj(x))`.
            allow_neg_eigval:       Double beta, letting the state transition
                                    have negative eigenvalues.
            conv_size:              Kernel size of the short convolutions.
            conv_bias:              Whether the short convolutions have a bias.
            norm_eps:               Epsilon of the per-head output RMSNorm.
            output_gate_activation: "swish" (== "silu") or "sigmoid".
            fp32:                   (zoo) Use fp32 hidden state and decay to
                                    improve accuracy.
            head_partitions:        (zoo) Split the heads into this many
                                    equal groups and run group `p`'s q/k/v,
                                    recurrence, output norm and gate on core
                                    `p`, or None to leave placement to the
                                    compiler. Must divide `num_heads`, and
                                    not exceed the target config's core count.
        """
        super().__init__()

        num_v_heads = num_heads if num_v_heads is None else num_v_heads
        head_v_dim = int(head_dim * expand_v)
        # FLA's check: the product only needs to be close to an integer.
        if not math.isclose(head_dim * expand_v, head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"head_dim * expand_v must be an integer, got {head_dim} * {expand_v}"
            )
        if num_v_heads % num_heads != 0:
            raise ValueError(
                f"num_v_heads ({num_v_heads}) must be a multiple of "
                f"num_heads ({num_heads})"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.num_v_heads = num_v_heads  # HV
        self.head_k_dim = head_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.allow_neg_eigval = allow_neg_eigval
        self.head_partitions = head_partitions

        H, HV, dk, dv = num_heads, num_v_heads, self.head_k_dim, self.head_v_dim

        # The groups hold FLA's q/k/v and output-gate modules, split by rows.
        P = head_partitions or 1
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=H // P,
                num_v_heads=HV // P,
                head_k_dim=dk,
                head_v_dim=dv,
                conv_size=conv_size,
                conv_bias=conv_bias,
                gate=output_gate_activation if use_gate else None,
                fp32=fp32,
            )
            for _ in range(P)
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        self.a_proj = nn.Linear(hidden_size, HV, bias=False)
        self.b_proj = nn.Linear(hidden_size, HV, bias=False)

        # FLA's initialisation
        self.A_log = nn.Parameter(torch.log(torch.empty(HV).uniform_(0, 16)))
        dt = torch.exp(
            torch.rand(HV) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv).
        self.o_norm = nn.RMSNorm(dv, eps=norm_eps)
        self.o_proj = nn.Linear(HV * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.head_expand_k = nn.Buffer(_head_expand(HV, dk), persistent=False)
        self.head_expand_v = nn.Buffer(_head_expand(HV, dv), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        beta = torch.sigmoid(self.b_proj(x))  # [T HV!]
        if self.allow_neg_eigval:
            beta = beta * 2
        dt = F.softplus(self.a_proj(x) + self.dt_bias)  # [T HV!]
        g = -torch.exp(self.A_log) * dt  # [T HV!] log-decay

        # Spread the per-head scalars over their heads' lanes. g stays a
        # log-decay until the step exponentiates it in fp32.
        g = g @ self.head_expand_k  # [T HV!] @ [HV! HV*dk] -> [T HV*dk!]
        beta = beta @ self.head_expand_v  # [T HV!] @ [HV! HV*dv] -> [T HV*dv!]

        # Each group takes its heads' lanes of g and beta, on its own core.
        nk = self.num_v_heads * self.head_k_dim // len(self.groups)
        nv = self.num_v_heads * self.head_v_dim // len(self.groups)
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # [T HV/P*dv!]
                o: torch.Tensor = group(
                    x,
                    g[:, p * nk : (p + 1) * nk],
                    beta[:, p * nv : (p + 1) * nv],
                    self.o_norm,
                )
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T HV*dv!]
        return self.o_proj(o)  # [T hidden_size!]

    def _split_group_keys(self, _module, state_dict, prefix, *_hook_args):
        """
        Load hook: split FLA's wide tensors into each group's rows.
        """
        grouped = {name.split(".")[0] for name in self.groups[0].state_dict()}
        for key in [key for key in state_dict if key.startswith(prefix)]:
            name = key[len(prefix) :]
            if name.split(".")[0] in grouped:
                # The groups hold equal numbers of heads, so equal rows.
                wide = state_dict.pop(key)
                for p, part in enumerate(wide.chunk(len(self.groups))):
                    state_dict[f"{prefix}groups.{p}.{name}"] = part

    @staticmethod
    def _join_group_keys(module, state_dict, prefix, _local_metadata):
        """
        Save hook: join each group's rows back into FLA's wide tensors.
        """
        # Static: torch marks a state-dict hook, and a bound method can't be.
        for name in module.groups[0].state_dict():
            parts = [
                state_dict.pop(f"{prefix}groups.{p}.{name}")
                for p in range(len(module.groups))
            ]
            state_dict[prefix + name] = torch.cat(parts)

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _HeadGroup(nn.Module):
    """
    A group of query/key heads and the value heads that read them: their
    q/k/v and output-gate projections, short convolutions and recurrence,
    which is what one core runs under `head_partitions`. The submodules carry
    FLA's names, and hold the group's rows of FLA's tensors.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_size: int,
        conv_bias: bool,
        gate: Optional[str],
        fp32: bool,
    ):
        super().__init__()
        self.num_heads = num_heads  # H
        self.num_v_heads = num_v_heads  # HV
        self.head_k_dim = head_k_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.gate = gate

        H, HV, dk, dv = num_heads, num_v_heads, head_k_dim, head_v_dim

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, HV * dv, bias=False)
        self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
        self.k_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
        self.v_conv1d = _ShortConvolution(HV * dv, conv_size, conv_bias)
        if gate is not None:
            self.g_proj = nn.Linear(hidden_size, HV * dv, bias=False)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_GatedDeltaRuleStep(HV, dk, dv, fp32))
        self.S0 = nn.Buffer(torch.zeros(HV, dk, dv), persistent=False)

    def forward(
        self, x: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, o_norm: nn.RMSNorm
    ) -> torch.Tensor:
        """
        Inputs:
               x: [T, hidden_size!]
               g: [T, HV*dk!]   log-decay, spread over the key lanes
            beta: [T, HV*dv!]   spread over the value lanes
        Output:
               o: [T, HV*dv!]   normalised and gated, ready for o_proj
        """
        H, HV = self.num_heads, self.num_v_heads
        dk, dv = self.head_k_dim, self.head_v_dim

        q = _short_conv(self.q_conv1d, self.q_proj(x))  # [T H*dk!]
        k = _short_conv(self.k_conv1d, self.k_proj(x))  # [T H*dk!]
        v = _short_conv(self.v_conv1d, self.v_proj(x))  # [T HV*dv!]
        q = _l2norm(q, H, dk, scale=dk**-0.5)  # [T H*dk!]
        k = _l2norm(k, H, dk)  # [T H*dk!]
        q = _repeat_heads(q, H, dk, HV // H)  # [T HV*dk!]
        k = _repeat_heads(k, H, dk, HV // H)  # [T HV*dk!]

        o: torch.Tensor = self.scan(
            [q, k, v, g, beta], self.S0, input_axis=[0] * 5, output_axis=0
        )  # [T HV*dv!]

        gate = None
        if self.gate == "sigmoid":
            gate = torch.sigmoid(self.g_proj(x))  # [T HV*dv!]
        elif self.gate is not None:
            gate = F.silu(self.g_proj(x))  # [T HV*dv!]
        return _gated_rmsnorm(o_norm, o, gate, HV, dv)  # [T HV*dv!]


class _GatedDeltaRuleStep(nn.Module):
    """
    One timestep of the gated delta rule, for a group of h heads with state S:
    [h, dk!, dv]. Both reads are from the old state, in one matmul, which keeps
    the state update off the output's critical path:

    ```
    a   = exp(g)                                  (fp32, _exp)
    r   = [a*q; a*k] @ S                          [h 2 dk!] @ [h dk! dv]
    d   = v - r_k
    w   = beta * d                                the delta-rule write
    o   = r_q + ((q . k) beta) d                  == S_new^T q
    S   = a * S + k w^T                           (fp32)
    ```

    since `S_new = diag(a) S + k w^T`, and `(diag(a) S)^T q = S^T (a*q)`. With
    fp32, the read takes its own bf16 exp(g): its multiplies by q and k are bf16
    anyway, and the fp32 exp, which only the state update needs, is then off
    the read's path.
    """

    @beartype
    def __init__(self, n_heads: int, d_key: int, d_value: int, fp32: bool):
        super().__init__()
        self.h, self.dk, self.dv = n_heads, d_key, d_value
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
               q, k: [h*dk!]       q pre-scaled by dk**-0.5; both l2-normalised
                  v: [h*dv!]
                  g: [h*dk!]       log-decay, spread over the key lanes
               beta: [h*dv!]       spread over the value lanes
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        beta = inputs[4].view(h, dv)  # [h dv!]

        a, a_read = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]

        # [h 2 dk!] @ [h dk! dv] -> [h 2 dv!]
        r = torch.stack([q * a_read, k * a_read], dim=1) @ S
        d = v - r[:, 1]  # [h dv!]
        w = beta * d  # [h dv!]
        # (q . k) beta, off the read's path, leaves one multiply after it.
        o = r[:, 0] + ((q * k).sum(-1, keepdim=True) * beta) * d  # [h dv!]

        with self.fp_context():
            # The one transpose, w: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! 1] * [h dk! dv] + [h dk! 1] * [h 1! dv] -> [h dk! dv]
            S = a.unsqueeze(-1) * S + k.unsqueeze(-1) * wT

        return o.reshape(h * dv), S


class _ShortConvolution(vollo_torch.nn.PaddedConv1d):
    """
    FLA's ShortConvolution, a causal depthwise conv, as a PaddedConv1d, which
    the streaming transform supports.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        bias: bool,
        activation: Optional[Literal["silu"]] = "silu",
    ):
        super().__init__(
            hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=bias
        )
        self.activation = activation
        # PaddedConv1d holds its weights under `conv.`; FLA's are top level.
        self.register_load_state_dict_pre_hook(self._load_fla_keys)
        self.register_state_dict_post_hook(self._save_fla_keys)

    @staticmethod
    def _load_fla_keys(_module, state_dict, prefix, *_hook_args):
        for name in ("weight", "bias"):
            if prefix + name in state_dict:
                state_dict[prefix + "conv." + name] = state_dict.pop(prefix + name)

    @staticmethod
    def _save_fla_keys(_module, state_dict, prefix, _local_metadata):
        # Static: torch marks a state-dict hook, and a bound method can't be.
        for name in ("weight", "bias"):
            if prefix + "conv." + name in state_dict:
                state_dict[prefix + name] = state_dict.pop(prefix + "conv." + name)


def _short_conv(conv: _ShortConvolution, x: torch.Tensor) -> torch.Tensor:
    """
    [T, C!] -> [T, C!]: FLA's ShortConvolution, which convolves over time, so
    wants time rightmost.
    """
    x = conv(x.transpose(0, 1)).transpose(0, 1)
    return F.silu(x) if conv.activation == "silu" else x


def _l2norm(
    x: torch.Tensor, heads: int, dim: int, eps: float = 1e-6, scale: float = 1.0
) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*dim!]: FLA's l2norm of each head,
    x / sqrt(sum(x^2) + eps), times `scale`.
    """
    x = x.reshape(-1, heads, dim)  # [T heads dim!]
    x = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)  # [T heads 1!]
    if scale != 1.0:
        x = x * scale
    return x.reshape(-1, heads * dim)  # [T heads*dim!]


def _gated_rmsnorm(
    norm: nn.RMSNorm,
    x: torch.Tensor,
    gate: Optional[torch.Tensor],
    heads: int,
    dim: int,
) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*dim!]: norm(x) * gate per head, or norm(x)
    without a gate. The weight and the gate multiply x beside the sum of
    squares, so only one multiply waits for the rsqrt.
    """
    x = x.reshape(-1, heads, dim)  # [T heads dim!]
    ms = (x * x).sum(-1, keepdim=True) * (1 / dim)  # [T heads 1!]
    if norm.weight is not None:
        x = x * norm.weight
    if gate is not None:
        x = x * gate.reshape(-1, heads, dim)
    x = x * torch.rsqrt(ms + norm.eps)  # [T heads dim!]
    return x.reshape(-1, heads * dim)  # [T heads*dim!]


def _repeat_heads(x: torch.Tensor, heads: int, dim: int, repeats: int) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*repeats*dim!]: each head `repeats` times in
    place, so output head i is input head i // repeats. This is FLA's order
    for both GVA (value heads sharing a query/key head) and GQA (query heads
    sharing a key/value head).
    """
    if repeats == 1:
        return x
    return torch.cat(
        [x[:, i * dim : (i + 1) * dim] for i in range(heads) for _ in range(repeats)],
        dim=-1,
    )


def _head_expand(heads: int, dim: int) -> torch.Tensor:
    """
    [heads, heads*dim], with E[i, j] = 1 iff lane j belongs to head i, so that
    `x @ E` spreads per-head scalars [T, heads!] over their lanes
    [T, heads*dim!] by contracting the data dimension rather than moving it.
    """
    return torch.eye(heads).repeat_interleave(dim, dim=1)


def _exp(g: torch.Tensor, fp32: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """
    exp(g) for a log-decay g. With fp32 the state's decay is 1 + expm1(g), the
    add in fp32. This is required to maintain accuracy when g is close to zero.
    """
    if not fp32:
        a = g.exp()
        return a, a
    e = torch.expm1(g)  # bf16
    with vollo_torch.Fp32Activations():
        a = e + 1
    return a, g.exp()


@beartype
def instance(
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    expand_v: int | float,
    fp32: bool,
    layers: int,
    config: vollo_compiler.Config,
) -> dict:
    # One group of heads per core when the heads fill the cores evenly, else
    # leave placement to the compiler.
    cores = config.num_cores
    partitions = cores if num_heads % cores == 0 else None

    input = torch.randn(2, hidden_size)

    model = nn.Sequential().extend(
        GatedDeltaNet(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            expand_v=expand_v,
            fp32=fp32,
            head_partitions=partitions,
        )
        for _ in range(layers)
    )

    return dict(
        model=model,
        x=input,
        time_axis=0,
        # Reading the state is a matmul by an activation.
        allow_dynamic_weights=True,
        meta=dict(
            fp32=fp32,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            expand_v=expand_v,
            layers=layers,
        ),
    )


SIZES = [
    dict(hidden_size=256, num_heads=6, head_dim=32, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=256, num_heads=6, head_dim=32, expand_v=1, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, num_heads=6, head_dim=64, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, expand_v=1, fp32=True, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, expand_v=1, fp32=False, layers=2),
    dict(hidden_size=512, num_heads=6, head_dim=64, expand_v=1, fp32=True, layers=2),
    dict(hidden_size=1024, num_heads=12, head_dim=64, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=1024, num_heads=12, head_dim=64, expand_v=1, fp32=True, layers=1),
]


if __name__ == "__main__":
    # Standalone: `uv run <this file>` prints each size's VM compute latency on a V80.
    config = vollo_compiler.Config.amd_v80_c6b32()
    print(f"VM estimates on {config.name}:")
    rows = []
    for size in SIZES:
        features = size.get("_features", [])
        if "_experimental" in size or not set(features) <= set(config.features):
            continue
        kwargs = {k: v for k, v in size.items() if not k.startswith("_")}
        args = instance(**kwargs, config=config)
        model, _ = vollo_torch.fx.prepare_shape(args["model"], args["x"])
        nnir = vollo_torch.fx.nnir.to_nnir(model)
        if args["time_axis"] is not None:
            nnir, _ = nnir.streaming_transform(args["time_axis"])
        try:
            program = nnir.to_program(
                config,
                allow_dynamic_weights=args.get("allow_dynamic_weights", False),
                quick_compile=args.get("quick_compile", False),
            )
            program.pack()
        except (vollo_compiler.AllocationError, vollo_compiler.SaveError) as e:
            cycles, latency = f"too big ({type(e).__name__})", None
        else:
            cycles = program.cycle_count_per_inference()
            latency = program.compute_duration_per_inference_us(spaced=True)
        params = sum(p.numel() for p in args["model"].parameters())
        rows.append(
            {
                "params (M)": params / 1e6,
                "compute cycles": cycles,
                "compute latency (us)": latency,
                **kwargs,
            }
        )
    print(tabulate(rows, headers="keys", floatfmt=".2f"))
