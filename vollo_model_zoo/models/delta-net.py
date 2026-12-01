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


class DeltaNet(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 1.0,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        use_beta: bool = True,
        use_gate: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        allow_neg_eigval: bool = False,
        qk_activation: Literal["silu", "relu", "elu", "identity"] = "silu",
        qk_norm: Literal["l2", "sum"] = "l2",
        norm_eps: float = 1e-5,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's DeltaNet layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2406.06484

        Per head, with a state S of shape [head_k_dim, head_v_dim]:

        ```
        q, k, v = silu(conv(W_q x)), silu(conv(W_k x)), silu(conv(W_v x))
        q, k    = l2norm(q) * head_k_dim**-0.5, l2norm(k)
        beta    = sigmoid(W_b x)
        S       = S + k (beta (v - S^T k))^T
        o       = RMSNorm(S^T q)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `d_model`, `layer_idx` and `use_short_conv` are not ported.

        Args:
            hidden_size:      Dimension of the input and output.
            expand_k:         head_k_dim = hidden_size * expand_k / num_heads.
            expand_v:         head_v_dim = hidden_size * expand_v / num_heads.
            num_heads:        Number of heads.
            use_beta:         Learn the write strength, beta = sigmoid(b_proj(x)),
                              rather than fix it at 1.
            use_gate:         Gate the normalised output with silu(g_proj(x)).
            conv_size:        Kernel size of the short convolutions.
            conv_bias:        Whether the short convolutions have a bias.
            allow_neg_eigval: Double beta, letting the state transition have
                              negative eigenvalues.
            qk_activation:    Activation of q and k: "silu" (in the
                              convolution), "relu", "elu" (elu + 1) or
                              "identity".
            qk_norm:          Normalisation of q and k: "l2" or "sum" (L1).
            norm_eps:         Epsilon of the per-head output RMSNorm.
            fp32:             (zoo) Use fp32 hidden state to improve accuracy.
            head_partitions:  (zoo) Split the heads into this many equal groups
                              and run group `p`'s q/k/v, recurrence and
                              output norm on core `p`, or None to leave
                              placement to the compiler. Must divide
                              `num_heads`, and not exceed the target config's
                              core count.
        """
        super().__init__()

        key_dim = round(hidden_size * expand_k)
        value_dim = round(hidden_size * expand_v)
        # FLA's checks: the products only need to be close to integers.
        if not math.isclose(hidden_size * expand_k, key_dim):
            raise ValueError(
                "hidden_size * expand_k must be an integer, "
                f"got {hidden_size} * {expand_k}"
            )
        if not math.isclose(hidden_size * expand_v, value_dim):
            raise ValueError(
                "hidden_size * expand_v must be an integer, "
                f"got {hidden_size} * {expand_v}"
            )
        if key_dim % num_heads != 0 or value_dim % num_heads != 0:
            raise ValueError(
                f"the key ({key_dim}) and value ({value_dim}) dims must be "
                f"multiples of num_heads ({num_heads})"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.use_beta = use_beta
        self.allow_neg_eigval = allow_neg_eigval
        self.use_gate = use_gate
        self.head_partitions = head_partitions

        H, dk, dv = num_heads, self.head_k_dim, self.head_v_dim

        # The groups hold FLA's q/k/v modules, split by rows.
        P = head_partitions or 1
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=H // P,
                head_k_dim=dk,
                head_v_dim=dv,
                conv_size=conv_size,
                conv_bias=conv_bias,
                qk_activation=qk_activation,
                qk_norm=qk_norm,
                fp32=fp32,
                # Without b_proj, beta is a constant the step folds in.
                beta=None if use_beta else (2.0 if allow_neg_eigval else 1.0),
            )
            for _ in range(P)
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        if use_beta:
            self.b_proj = nn.Linear(hidden_size, H, bias=False)

        if use_gate:
            self.g_proj = nn.Linear(hidden_size, H * dv, bias=False)
        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv).
        self.o_norm = nn.RMSNorm(dv, eps=norm_eps)
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        if use_beta:
            self.head_expand_v = nn.Buffer(_head_expand(H, dv), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        # Without b_proj, beta is a constant the step already holds.
        beta = gate = None
        if self.use_beta:
            beta = torch.sigmoid(self.b_proj(x))  # [T H!]
            if self.allow_neg_eigval:
                beta = beta * 2
            # Spread the per-head scalars over their heads' lanes.
            beta = beta @ self.head_expand_v  # [T H!] @ [H! H*dv] -> [T H*dv!]

        if self.use_gate:
            gate = F.silu(self.g_proj(x))  # [T H*dv!]

        # Each group takes its heads' lanes of beta and the gate, on its own core.
        nv = self.num_heads * self.head_v_dim // len(self.groups)
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # [T H/P*dv!]
                o: torch.Tensor = group(
                    x,
                    None if beta is None else beta[:, p * nv : (p + 1) * nv],
                    None if gate is None else gate[:, p * nv : (p + 1) * nv],
                    self.o_norm,
                )
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T H*dv!]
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
    A group of heads: their q/k/v projections, short convolutions and
    recurrence, which is what one core runs under `head_partitions`. The
    submodules carry FLA's names, and hold the group's rows of FLA's tensors.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_size: int,
        conv_bias: bool,
        qk_activation: str,
        qk_norm: str,
        fp32: bool,
        beta: Optional[float],
    ):
        """
        beta: a constant write strength for every head, or None to take it as
        an input to `forward`.
        """
        super().__init__()
        self.num_heads = num_heads  # H
        self.head_k_dim = head_k_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.qk_activation = qk_activation
        self.qk_norm = qk_norm

        H, dk, dv = num_heads, head_k_dim, head_v_dim

        qk_act = "silu" if qk_activation == "silu" else None
        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, H * dv, bias=False)
        self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias, qk_act)
        self.k_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias, qk_act)
        self.v_conv1d = _ShortConvolution(H * dv, conv_size, conv_bias)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_DeltaRuleStep(H, dk, dv, fp32, beta))
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        beta: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        o_norm: nn.RMSNorm,
    ) -> torch.Tensor:
        """
        Inputs:
               x: [T, hidden_size!]
            beta: [T, H*dv!]   spread over the value lanes, or None when
                               constant
            gate: [T, H*dv!]   the activated output gate, or None
        Output:
               o: [T, H*dv!]   normalised (and gated), ready for o_proj
        """
        H, dk, dv = self.num_heads, self.head_k_dim, self.head_v_dim

        q = _short_conv(self.q_conv1d, self.q_proj(x))  # [T H*dk!]
        k = _short_conv(self.k_conv1d, self.k_proj(x))  # [T H*dk!]
        v = _short_conv(self.v_conv1d, self.v_proj(x))  # [T H*dv!]
        if self.qk_activation == "relu":
            q, k = torch.relu(q), torch.relu(k)
        elif self.qk_activation == "elu":
            q, k = _elu_p1(q), _elu_p1(k)
        if self.qk_norm == "l2":
            q = _l2norm(q, H, dk, scale=dk**-0.5)  # [T H*dk!]
            k = _l2norm(k, H, dk)  # [T H*dk!]
        else:
            q = _sum_norm(q, H, dk) * dk**-0.5  # [T H*dk!]
            k = _sum_norm(k, H, dk)  # [T H*dk!]

        inputs = [q, k, v] if beta is None else [q, k, v, beta]
        o: torch.Tensor = self.scan(
            inputs, self.S0, input_axis=[0] * len(inputs), output_axis=0
        )  # [T H*dv!]
        o = o_norm(o.reshape(-1, H, dv)).reshape(-1, H * dv)  # [T H*dv!]
        if gate is not None:
            o = o * gate
        return o


class _DeltaRuleStep(nn.Module):
    """
    One timestep of the delta rule, for a group of h heads with state S:
    [h, dk!, dv]. Both reads are from the old state, in one matmul, which keeps
    the state update off the output's critical path:

    ```
    r   = [q; k] @ S                              [h 2 dk!] @ [h dk! dv]
    w   = beta * (v - r_k)                        the delta-rule write
    o   = r_q + (q . k) w                         == S_new^T q
    S   = S + k w^T                               (fp32)
    ```

    since `S_new = S + k w^T`.
    """

    @beartype
    def __init__(
        self,
        n_heads: int,
        d_key: int,
        d_value: int,
        fp32: bool,
        beta: Optional[float] = None,
    ):
        """
        beta: a constant write strength for every head, or None to take it as
        the step's fourth input.
        """
        super().__init__()
        self.h, self.dk, self.dv = n_heads, d_key, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext
        self.beta = beta

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
               q, k: [h*dk!]       q pre-scaled by dk**-0.5; both normalised
                  v: [h*dv!]
               beta: [h*dv!]       spread over the value lanes (absent when
                                   constant)
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        beta = inputs[3].view(h, dv) if self.beta is None else self.beta  # [h dv!]

        # [h 2 dk!] @ [h dk! dv] -> [h 2 dv!]
        r = torch.stack([q, k], dim=1) @ S
        w = beta * (v - r[:, 1])  # [h dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * w  # [h dv!]

        with self.fp_context():
            # The one transpose, w: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! dv] + [h dk! 1] * [h 1! dv] -> [h dk! dv]
            S = S + k.unsqueeze(-1) * wT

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


def _elu_p1(x: torch.Tensor) -> torch.Tensor:
    """
    FLA's elu_p1, elu(x) + 1. F.elu is unsupported, and `where` evaluates both
    branches, so exp's overflow for large x is discarded.
    """
    return torch.where(x >= 0, x + 1, torch.exp(x))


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


def _sum_norm(x: torch.Tensor, heads: int, dim: int, eps: float = 1e-6) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*dim!]: FLA's sum_norm of each head,
    F.normalize(x, p=1) == x / max(sum(|x|), eps). F.normalize and abs are
    unsupported.
    """
    x = x.reshape(-1, heads, dim)  # [T heads dim!]
    norm = torch.maximum(x, -x).sum(-1, keepdim=True)  # [T heads 1!]
    x = x / torch.clamp(norm, min=eps)  # [T heads dim!]
    return x.reshape(-1, heads * dim)  # [T heads*dim!]


def _head_expand(heads: int, dim: int) -> torch.Tensor:
    """
    [heads, heads*dim], with E[i, j] = 1 iff lane j belongs to head i, so that
    `x @ E` spreads per-head scalars [T, heads!] over their lanes
    [T, heads*dim!] by contracting the data dimension rather than moving it.
    """
    return torch.eye(heads).repeat_interleave(dim, dim=1)


@beartype
def instance(
    hidden_size: int,
    num_heads: int,
    head_dim: int,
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
        DeltaNet(
            hidden_size=hidden_size,
            num_heads=num_heads,
            # FLA sets the head widths through hidden_size's expansion ratios.
            expand_k=num_heads * head_dim / hidden_size,
            expand_v=num_heads * head_dim / hidden_size,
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
            layers=layers,
        ),
    )


SIZES = [
    dict(hidden_size=320, num_heads=6, head_dim=32, fp32=False, layers=1),
    dict(hidden_size=320, num_heads=6, head_dim=32, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=True, layers=1),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=False, layers=2),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=True, layers=2),
    dict(hidden_size=1280, num_heads=12, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=1280, num_heads=12, head_dim=64, fp32=True, layers=1),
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
