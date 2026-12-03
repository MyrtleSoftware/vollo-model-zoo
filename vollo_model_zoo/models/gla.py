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


class GatedLinearAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 0.5,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        num_kv_heads: Optional[int] = None,
        feature_map: Optional[Literal["relu", "sigmoid", "silu", "swish"]] = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        use_output_gate: bool = True,
        gate_fn: Literal["swish", "silu", "sigmoid"] = "swish",
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        gate_low_rank_dim: int = 16,
        clamp_min: Optional[float] = None,
        fuse_norm: bool = True,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's Gated Linear Attention layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2312.06635

        Per head, with a state S of shape [head_k_dim, head_v_dim]:

        ```
        q, k, v = W_q x, W_k x, W_v x
        g       = logsigmoid(W_gk2 W_gk1 x + b) / gate_logit_normalizer
        S       = diag(exp(g)) S + k v^T
        o       = RMSNorm(S^T q * head_k_dim**-0.5) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` and `layer_idx` are not ported.
          - `feature_map` and `gate_fn` take only relu, sigmoid and silu/swish.
          - `elementwise_affine` is `bool`, not `bool | None`.

        Args:
            hidden_size:           Dimension of the input and output.
            expand_k:              head_k_dim = hidden_size * expand_k // num_heads.
            expand_v:              head_v_dim = hidden_size * expand_v // num_heads.
            num_heads:             Number of query (and value) heads.
            num_kv_heads:          Number of key/value heads, a divisor of
                                   `num_heads`. Fewer is Grouped Query
                                   Attention: head `i` reads the key, value and
                                   gate of head `i // (num_heads //
                                   num_kv_heads)`.
            feature_map:           Activation applied to q and k, or None.
            use_short_conv:        Run q, k and v through causal depthwise
                                   convolutions and silu.
            conv_size:             Kernel size of the short convolutions.
            conv_bias:             Whether the short convolutions have a bias.
            use_output_gate:       Gate the normalised output with
                                   `gate_fn(g_proj(x))`.
            gate_fn:               "swish" (== "silu") or "sigmoid".
            elementwise_affine:    Whether the output RMSNorm has a weight.
            norm_eps:              Epsilon of the per-head output RMSNorm.
            gate_logit_normalizer: Divides the forget gate's logsigmoid.
            gate_low_rank_dim:     Rank of the forget gate's projection.
            clamp_min:             Lower bound on the forget gate's log, or None.
            fuse_norm:             Name the norm `g_norm_swish_gate` (FLA's
                                   fused norm and swish gate), not `g_norm`,
                                   when gate_fn is "swish" and use_output_gate.
            fp32:                  (zoo) Use fp32 hidden state and decay to
                                   improve accuracy.
            head_partitions:       (zoo) Split the heads into this many equal
                                   groups and run group `p`'s recurrence and
                                   output norm on core `p`, or None to leave
                                   placement to the compiler. Must divide
                                   `num_heads`, and not exceed the target
                                   config's core count.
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
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.num_kv_heads = num_kv_heads  # KVH
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.feature_map = feature_map
        self.use_short_conv = use_short_conv
        self.use_output_gate = use_output_gate
        self.gate_fn = gate_fn
        self.gate_logit_normalizer = gate_logit_normalizer
        self.clamp_min = clamp_min
        self.fuse_norm_and_gate = gate_fn == "swish" and fuse_norm and use_output_gate
        self.head_partitions = head_partitions

        H, KVH, dk, dv = num_heads, num_kv_heads, self.head_k_dim, self.head_v_dim

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, KVH * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, KVH * dv, bias=False)
        if use_short_conv:
            self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.k_conv1d = _ShortConvolution(KVH * dk, conv_size, conv_bias)
            self.v_conv1d = _ShortConvolution(KVH * dv, conv_size, conv_bias)
        if use_output_gate:
            self.g_proj = nn.Linear(hidden_size, H * dv, bias=False)
        self.gk_proj = nn.Sequential(
            nn.Linear(hidden_size, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, KVH * dk, bias=True),
        )

        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv),
        # under whichever name FLA gives it.
        o_norm = nn.RMSNorm(dv, eps=norm_eps, elementwise_affine=elementwise_affine)
        if self.fuse_norm_and_gate:
            self.g_norm_swish_gate = o_norm
        else:
            self.g_norm = o_norm
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_GatedLinearAttentionStep(H // P, dk, dv, fp32))
            for _ in range(P)
        )
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        H, KVH = self.num_heads, self.num_kv_heads
        dk, dv = self.head_k_dim, self.head_v_dim

        # The forget gate, as a log-decay per key lane, exponentiated in fp32
        # inside the step. logsigmoid(x) / n == softplus(-x) / -n, which folds
        # the outer negation into the division (one op fewer).
        g = F.softplus(-self.gk_proj(x))  # [T KVH*dk!] -logsigmoid
        g = g / -self.gate_logit_normalizer  # [T KVH*dk!] log-decay
        if self.clamp_min is not None:
            g = torch.clamp(g, min=self.clamp_min)  # [T KVH*dk!]

        gate = None
        if self.use_output_gate:
            gate = self.g_proj(x)  # [T H*dv!]
            if self.gate_fn == "sigmoid":
                gate = torch.sigmoid(gate)
            else:
                gate = F.silu(gate)
        o_norm = self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm

        q = self.q_proj(x)  # [T H*dk!]
        k = self.k_proj(x)  # [T KVH*dk!]
        v = self.v_proj(x)  # [T KVH*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)  # [T H*dk!]
            k = _short_conv(self.k_conv1d, k)  # [T KVH*dk!]
            v = _short_conv(self.v_conv1d, v)  # [T KVH*dv!]
        if self.feature_map is not None:
            q = _activation(self.feature_map, q)  # [T H*dk!]
            k = _activation(self.feature_map, k)  # [T KVH*dk!]
        # FLA's kernel scales q by dk**-0.5.
        q = q * dk**-0.5  # [T H*dk!]
        k = _repeat_heads(k, KVH, dk, H // KVH)  # [T H*dk!]
        v = _repeat_heads(v, KVH, dv, H // KVH)  # [T H*dv!]
        g = _repeat_heads(g, KVH, dk, H // KVH)  # [T H*dk!]

        # Each group slices its heads from the wide activations; only its
        # recurrence, norm and gate are pinned to its core.
        h = H // len(self.scans)  # heads per group
        outs = []
        for p, scan in enumerate(self.scans):
            fk = slice(p * h * dk, (p + 1) * h * dk)
            fv = slice(p * h * dv, (p + 1) * h * dv)
            with self._on_core(p):
                o: torch.Tensor = scan(
                    [q[:, fk], k[:, fk], v[:, fv], g[:, fk]],
                    self.S0[p * h : (p + 1) * h],  # [h dk! dv]
                    input_axis=[0] * 4,
                    output_axis=0,
                )  # [T h*dv!]
                o = _gated_rmsnorm(
                    o_norm, o, None if gate is None else gate[:, fv], h, dv
                )  # [T h*dv!]
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T H*dv!]
        return self.o_proj(o)  # [T hidden_size!]

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _GatedLinearAttentionStep(nn.Module):
    """
    One timestep of gated linear attention, for a group of h heads with state S:
    [h, dk!, dv]. The read is from the old state, which keeps the state update
    off the output's critical path:

    ```
    a   = exp(g)                                  (fp32, _exp)
    r   = (a*q) @ S                               [h 1 dk!] @ [h dk! dv]
    w   = v                                       no delta rule
    o   = r + (q . k) w                           == S_new^T q
    S   = a * S + k w^T                           (fp32)
    ```

    since `S_new = diag(a) S + k w^T`, and `(diag(a) S)^T q = S^T (a*q)`. With
    fp32, the read takes its own bf16 exp(g), which keeps the fp32 exp off the
    read's path.

    The key lanes are the state's data dimension, so the per-key decay
    multiplies S lane by lane and only w is transposed for the outer product.
    With the value lanes as the data dimension instead, both k and the decay
    would have to be transposed.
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
               q, k: [h*dk!]       q pre-scaled by dk**-0.5
                  v: [h*dv!]
                  g: [h*dk!]       log-decay on the key lanes
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]

        a, a_read = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]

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


def _activation(name: str, x: torch.Tensor) -> torch.Tensor:
    """
    FLA's ACT2FN[name], for the names Vollo supports.
    """
    if name == "relu":
        return F.relu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    return F.silu(x)  # "silu" == "swish"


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
        GatedLinearAttention(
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
