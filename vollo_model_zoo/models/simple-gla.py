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


class SimpleGatedLinearAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 1.0,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        num_kv_heads: Optional[int] = None,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        gate_fn: Literal["swish", "silu", "sigmoid"] = "swish",
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        fuse_norm: bool = True,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's Simple GLA layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2312.06635

        GLA with one scalar gate per head instead of one per key. Per head,
        with a state S of shape [head_k_dim, head_v_dim]:

        ```
        q, k, v = silu(conv(W_q x)), silu(conv(W_k x)), silu(conv(W_v x))
        q       = q * head_k_dim**-0.5
        g       = logsigmoid(W_gk x + b_gk) / gate_logit_normalizer
        S       = exp(g) S + k v^T
        o       = RMSNorm(S^T q) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx` and `feature_map` are not ported.
          - `gate_fn` is limited to "swish", "silu" and "sigmoid".
          - `elementwise_affine` is `bool`, not `bool | None`.

        Args:
            hidden_size:            Dimension of the input and output.
            expand_k:               Total key dimension is hidden_size * expand_k.
            expand_v:               Total value dimension is
                                    hidden_size * expand_v.
            num_heads:              Number of heads; each takes an equal share
                                    of the key and value dimensions.
            num_kv_heads:           Number of key/value heads, dividing
                                    `num_heads`. Fewer key/value heads than
                                    heads is Grouped Query Attention: head `i`
                                    reads the key/value of head `i // (num_heads
                                    // num_kv_heads)`.
            use_short_conv:         Pass q, k and v through short convolutions
                                    and silu.
            conv_size:              Kernel size of the short convolutions.
            conv_bias:              Whether the short convolutions have a bias.
            gate_fn:                Output gate activation: "swish" (== "silu")
                                    or "sigmoid".
            elementwise_affine:     Whether the per-head output RMSNorm has a
                                    weight.
            norm_eps:               Epsilon of the per-head output RMSNorm.
            gate_logit_normalizer:  Divides the log-decay; larger is slower.
            fuse_norm:              FLA's kernel choice, kept because it names
                                    the norm `g_norm_swish_gate` (with "swish")
                                    rather than `g_norm`.
            fp32:                   (zoo) Use fp32 hidden state and decay to
                                    improve accuracy.
            head_partitions:        (zoo) Split the heads into this many equal
                                    groups and run group `p`'s q/k/v,
                                    recurrence, output norm and gate on core
                                    `p`, or None to leave placement to the
                                    compiler. Must divide `num_kv_heads`, so
                                    that a group holds whole key/value heads,
                                    and not exceed the target config's core
                                    count.
        """
        super().__init__()

        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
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
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be a multiple of "
                f"num_kv_heads ({num_kv_heads})"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_kv_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_kv_heads ({num_kv_heads})"
            )

        self.num_heads = num_heads  # H
        self.num_kv_heads = num_kv_heads  # KVH
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.gate_logit_normalizer = gate_logit_normalizer
        self.fuse_norm_and_gate = gate_fn == "swish" and fuse_norm
        self.head_partitions = head_partitions

        H, KVH, dk, dv = num_heads, num_kv_heads, self.head_k_dim, self.head_v_dim

        # The groups hold FLA's q/k/v and output-gate modules, split by rows.
        P = head_partitions or 1
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=KVH // P,
                num_q_heads=H // P,
                head_k_dim=dk,
                head_v_dim=dv,
                use_short_conv=use_short_conv,
                conv_size=conv_size,
                conv_bias=conv_bias,
                gate=gate_fn,
                fp32=fp32,
            )
            for _ in range(P)
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        self.gk_proj = nn.Linear(hidden_size, H)

        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv),
        # under whichever name FLA gives it. q goes unscaled: RMSNorm(c * y)
        # == RMSNorm(y) with eps / c**2 for eps, so dk**-0.5 moves into eps.
        o_norm = nn.RMSNorm(
            dv, eps=norm_eps * dk, elementwise_affine=elementwise_affine
        )
        if self.fuse_norm_and_gate:
            self.g_norm_swish_gate = o_norm
        else:
            self.g_norm = o_norm
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.head_expand_k = nn.Buffer(_head_expand(H, dk), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        # logsigmoid(x) / n == softplus(-x) / -n, which folds the outer
        # negation into the division (one op fewer).
        g = F.softplus(-self.gk_proj(x))  # [T H!] -logsigmoid
        g = g / -self.gate_logit_normalizer  # [T H!] log-decay

        # Spread the per-head scalars over their heads' lanes. g stays a
        # log-decay until the step exponentiates it in fp32.
        g = g @ self.head_expand_k  # [T H!] @ [H! H*dk] -> [T H*dk!]

        o_norm = self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm

        # Each group takes its heads' lanes of g, on its own core.
        nk = self.num_heads * self.head_k_dim // len(self.groups)
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # [T H/P*dv!]
                o: torch.Tensor = group(x, g[:, p * nk : (p + 1) * nk], o_norm)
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
    A group of key/value heads and the query heads that read them: their
    q/k/v and output-gate projections, short convolutions and recurrence,
    which is what one core runs under `head_partitions`. The submodules carry
    FLA's names, and hold the group's rows of FLA's tensors.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_q_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        use_short_conv: bool,
        conv_size: int,
        conv_bias: bool,
        gate: str,
        fp32: bool,
    ):
        super().__init__()
        # num_heads counts the shared key/value heads, which the groups split;
        # num_q_heads the query heads reading them.
        self.num_heads = num_heads  # KVH
        self.num_q_heads = num_q_heads  # H
        self.head_k_dim = head_k_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.use_short_conv = use_short_conv
        self.gate = gate

        H, KVH, dk, dv = num_q_heads, num_heads, head_k_dim, head_v_dim

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, KVH * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, KVH * dv, bias=False)
        if use_short_conv:
            self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.k_conv1d = _ShortConvolution(KVH * dk, conv_size, conv_bias)
            self.v_conv1d = _ShortConvolution(KVH * dv, conv_size, conv_bias)
        self.g_proj = nn.Linear(hidden_size, H * dv, bias=False)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_GatedLinearAttentionStep(H, dk, dv, fp32))
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)

    def forward(
        self, x: torch.Tensor, g: torch.Tensor, o_norm: nn.RMSNorm
    ) -> torch.Tensor:
        """
        Inputs:
               x: [T, hidden_size!]
               g: [T, H*dk!]   log-decay, spread over the key lanes
        Output:
               o: [T, H*dv!]   normalised and gated, ready for o_proj
        """
        H, KVH = self.num_q_heads, self.num_heads
        dk, dv = self.head_k_dim, self.head_v_dim

        q = self.q_proj(x)  # [T H*dk!]
        k = self.k_proj(x)  # [T KVH*dk!]
        v = self.v_proj(x)  # [T KVH*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)  # [T H*dk!]
            k = _short_conv(self.k_conv1d, k)  # [T KVH*dk!]
            v = _short_conv(self.v_conv1d, v)  # [T KVH*dv!]
        k = _repeat_heads(k, KVH, dk, H // KVH)  # [T H*dk!]
        v = _repeat_heads(v, KVH, dv, H // KVH)  # [T H*dv!]

        o: torch.Tensor = self.scan(
            [q, k, v, g], self.S0, input_axis=[0] * 4, output_axis=0
        )  # [T H*dv!]

        if self.gate == "sigmoid":
            gate = torch.sigmoid(self.g_proj(x))  # [T H*dv!]
        else:
            gate = F.silu(self.g_proj(x))  # [T H*dv!]
        return _gated_rmsnorm(o_norm, o, gate, H, dv)  # [T H*dv!]


class _GatedLinearAttentionStep(nn.Module):
    """
    One timestep of gated linear attention, for a group of h heads with state S:
    [h, dk!, dv]. The read is from the old state, which keeps the state update
    off the output's critical path:

    ```
    a   = exp(g)                                  (fp32; bf16 for the read)
    r   = (a*q) @ S                               [h 1 dk!] @ [h dk! dv]
    w   = v                                       no delta rule
    o   = r + (q . k) w                           == S_new^T q
    S   = a * S + k w^T                           (fp32)
    ```

    since `S_new = diag(a) S + k w^T`, and `(diag(a) S)^T q = S^T (a*q)`.

    The key lanes are the state's data dimension, so the outer product
    transposes w (dv lanes).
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
               q, k: [h*dk!]       q unscaled: dk**-0.5 is in the norm's eps
                  v: [h*dv!]
                  g: [h*dk!]       log-decay, spread over the key lanes
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]

        g = inputs[3].view(h, dk)  # [h dk!]
        a, a_read = _exp(g, self.fp32)  # [h dk!] the state's and the read's decay

        # With fp32, the read takes its own bf16 exp, which keeps the fp32 exp
        # off the read's path.
        # [h 1 dk!] @ [h dk! dv] -> [h 1 dv!]
        r = (q * a_read).unsqueeze(1) @ S
        w = v  # [h dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * w  # [h dv!]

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
    expand_k: float,
    expand_v: float,
    num_heads: int,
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
        SimpleGatedLinearAttention(
            hidden_size=hidden_size,
            expand_k=expand_k,
            expand_v=expand_v,
            num_heads=num_heads,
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
            expand_k=expand_k,
            expand_v=expand_v,
            num_heads=num_heads,
            layers=layers,
        ),
    )


SIZES = [
    dict(
        hidden_size=256,
        expand_k=192 / 256,
        expand_v=192 / 256,
        num_heads=6,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=256,
        expand_k=192 / 256,
        expand_v=192 / 256,
        num_heads=6,
        fp32=True,
        layers=1,
    ),
    # ~1M parameters baseline
    dict(
        hidden_size=512,
        expand_k=384 / 512,
        expand_v=384 / 512,
        num_heads=6,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=512,
        expand_k=384 / 512,
        expand_v=384 / 512,
        num_heads=6,
        fp32=True,
        layers=1,
    ),
    dict(
        hidden_size=512,
        expand_k=384 / 512,
        expand_v=384 / 512,
        num_heads=6,
        fp32=False,
        layers=2,
    ),
    dict(
        hidden_size=512,
        expand_k=384 / 512,
        expand_v=384 / 512,
        num_heads=6,
        fp32=True,
        layers=2,
    ),
    dict(
        hidden_size=1024,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
        num_heads=12,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=1024,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
        num_heads=12,
        fp32=True,
        layers=1,
    ),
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
