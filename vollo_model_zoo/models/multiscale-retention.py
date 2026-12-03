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


class MultiScaleRetention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 1.0,
        expand_v: int | float = 2.0,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        use_output_gate: bool = True,
        gate_fn: Literal["swish", "silu", "sigmoid"] = "swish",
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        fuse_norm: bool = True,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's RetNet layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2307.08621

        Per head h, with a state S of shape [head_k_dim, head_v_dim]:

        ```
        q, k, v = W_q x, W_k x, W_v x
        q, k    = RoPE(q, t), RoPE(k, t)             position t, base 1e4
        gamma   = 1 - 2**(-5 - h)                    a constant decay
        S       = gamma S + k v^T
        o       = RMSNorm(S^T q * head_k_dim**-0.5) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx` and `feature_map` are not ported.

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
            use_output_gate:        Gate the normalised output with
                                    `gate_fn(g_proj(x))`.
            gate_fn:                Output gate activation: "swish" (== "silu")
                                    or "sigmoid".
            elementwise_affine:     Whether the per-head output RMSNorm has a
                                    weight.
            norm_eps:               Epsilon of the per-head output RMSNorm.
            fuse_norm:              FLA's kernel choice, kept because it names
                                    the norm `g_norm_swish_gate` (with "swish"
                                    and the output gate) rather than `g_norm`.
            fp32:                   (zoo) Use fp32 hidden state and RoPE to
                                    improve accuracy.
            head_partitions:        (zoo) Split the heads into this many equal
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
        # FLA's checks: RotaryEmbedding rotates pairs of lanes (head_k_dim
        # even), and the layer caps head_k_dim at 256.
        if (key_dim // num_heads) % 2 != 0 or key_dim // num_heads > 256:
            raise ValueError(
                f"head_k_dim ({key_dim // num_heads}) must be even and at most 256"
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
        self.fuse_norm_and_gate = gate_fn == "swish" and fuse_norm and use_output_gate
        self.head_partitions = head_partitions

        H, KVH, dk, dv = num_heads, num_kv_heads, self.head_k_dim, self.head_v_dim

        # FLA's constants: retention's decay per head, and RotaryEmbedding's
        # angle per pair of key lanes (i, i + dk/2) for one step.
        gamma = 1 - 2.0 ** (-5.0 - torch.arange(H, dtype=torch.float))  # [H]
        theta = 10000.0 ** -(torch.arange(0, dk, 2, dtype=torch.float) / dk)

        self.use_short_conv = use_short_conv
        self.gate = gate_fn if use_output_gate else None
        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, KVH * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, KVH * dv, bias=False)
        if use_output_gate:
            self.g_proj = nn.Linear(hidden_size, H * dv, bias=False)
        if use_short_conv:
            self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.k_conv1d = _ShortConvolution(KVH * dk, conv_size, conv_bias)
            self.v_conv1d = _ShortConvolution(KVH * dv, conv_size, conv_bias)

        # Constants: persistent=False keeps them out of the state dict.
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)
        # RoPE's phasor at t = 0: cos 0 on every key lane, sin 0 (see the step).
        self.pc0 = nn.Buffer(torch.ones(dk), persistent=False)
        self.ps0 = nn.Buffer(torch.zeros(dk), persistent=False)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        h = H // P
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(
                _RetentionStep(gamma[p * h : (p + 1) * h], theta, dv, fp32)
            )
            for p in range(P)
        )

        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv),
        # under whichever name FLA gives it.
        o_norm = nn.RMSNorm(dv, eps=norm_eps, elementwise_affine=elementwise_affine)
        if self.fuse_norm_and_gate:
            self.g_norm_swish_gate = o_norm
        else:
            self.g_norm = o_norm
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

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
        h = H // len(self.scans)  # heads per group
        o_norm = self.g_norm_swish_gate if self.fuse_norm_and_gate else self.g_norm

        q = self.q_proj(x)  # [T H*dk!]
        k = self.k_proj(x)  # [T KVH*dk!]
        v = self.v_proj(x)  # [T KVH*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)  # [T H*dk!]
            k = _short_conv(self.k_conv1d, k)  # [T KVH*dk!]
            v = _short_conv(self.v_conv1d, v)  # [T KVH*dv!]
        k = _repeat_heads(k, KVH, dk, H // KVH)  # [T H*dk!]
        v = _repeat_heads(v, KVH, dv, H // KVH)  # [T H*dv!]
        gate = None
        if self.gate == "sigmoid":
            gate = torch.sigmoid(self.g_proj(x))  # [T H*dv!]
        elif self.gate is not None:
            gate = F.silu(self.g_proj(x))  # [T H*dv!]

        # Each group of heads is sliced out of the wide activations; only the
        # recurrence and its norm and gate are pinned to a core.
        outs = []
        for p, scan in enumerate(self.scans):
            h0 = p * h
            fk = slice(h0 * dk, (h0 + h) * dk)
            fv = slice(h0 * dv, (h0 + h) * dv)
            with self._on_core(p):
                o: torch.Tensor = scan(
                    [q[:, fk], k[:, fk], v[:, fv]],
                    [self.S0[h0 : h0 + h], self.pc0, self.ps0],
                    input_axis=[0] * 3,
                    output_axis=0,
                )  # [T h*dv!]
                g = None if gate is None else gate[:, fv]
                o = _gated_rmsnorm(o_norm, o, g, h, dv)  # [T h*dv!]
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


class _RetentionStep(nn.Module):
    """
    One timestep of retention with RoPE, for a group of h heads with state P:
    [h, dk, dv!], held pre-decayed and pre-scaled (`P = gamma s S`, with
    `s = dk**-0.5`), and RoPE's phasor at the current position on the key
    lanes (dk!), `pc = [cos(t theta), cos(t theta)]`,
    `ps = [-sin(t theta), sin(t theta)]`:

    ```
    q~, k~ = q pc + swap_halves(q) ps, likewise k      RoPE at t
    o      = P^T q~ + s (q . k) v                   == s S_new^T q~
    P      = gamma P + (gamma s k~) v^T             (fp32)
    pc, ps = pc, ps rotated by theta, renormalised  (fp32)
    ```

    `q~ . k~ == q . k` at one step, so the current token's term skips RoPE.
    Renormalising keeps rounding from growing the phasor over an unbounded
    stream; its phase may still drift, which only shows as a drift between a
    key's step and the query's.

    The value lanes are the state's data dimension, so the outer product
    transposes k (dk lanes) rather than v (dv lanes, twice as many in RetNet).
    """

    @beartype
    def __init__(
        self, gamma: torch.Tensor, theta: torch.Tensor, d_value: int, fp32: bool
    ):
        super().__init__()
        self.h, self.dk, self.dv = len(gamma), 2 * len(theta), d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

        h, dk = self.h, self.dk
        cos, sin = torch.cos(theta), torch.sin(theta)  # [dk/2]
        self.cos = nn.Buffer(torch.cat([cos, cos]), persistent=False)  # [dk]
        self.sin = nn.Buffer(torch.cat([sin, -sin]), persistent=False)  # [dk]
        self.scale = dk**-0.5
        self.gamma_k = nn.Buffer(
            (gamma[:, None] * self.scale).expand(h, dk).clone(), persistent=False
        )  # [h dk]
        self.gamma_S = nn.Buffer(
            gamma[:, None, None].clone(), persistent=False
        )  # [h 1 1]

    def forward(self, inputs: list[torch.Tensor], states: list[torch.Tensor]):
        """
        Inputs:
               q, k: [h*dk!]       neither scaled nor rotated
                  v: [h*dv!]
                  P: [h, dk, dv!]
             pc, ps: [dk!]         the phasor at this step

        Returns:
                  o: [h*dv!]
                  P: [h, dk, dv!]
             pc, ps: [dk!]         the phasor at the next step
        """
        h, dk, dv = self.h, self.dk, self.dv
        P, pc, ps = states[0], states[1], states[2]
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]

        # RoPE at t: lanes (i, i + dk/2) rotate together, so with the halves
        # swapped, x pc + swap(x) ps, lane-wise.
        q_r = q * pc + torch.cat([q[:, dk // 2 :], q[:, : dk // 2]], dim=1) * ps

        r = q_r.unsqueeze(1) @ P  # [h 1 dk!] @ [h dk dv!] -> [h 1 dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * self.scale * v  # [h dv!]

        with self.fp_context():
            k_r = k * pc + torch.cat([k[:, dk // 2 :], k[:, : dk // 2]], dim=1) * ps
            kg = k_r * self.gamma_k  # [h dk!]
            # The one transpose, kg: [h dk!] -> [h dk 1!], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            kgT = torch.stack([kg[:, i : i + 1] for i in range(dk)], dim=1)
            # [h 1 1] * [h dk dv!] + [h dk 1!] * [h 1 dv!] -> [h dk dv!]
            P = self.gamma_S * P + kgT * v.unsqueeze(1)  # [h dk dv!]
            # Renormalised by one Newton step of |phasor|^-1.
            pc_n = pc * self.cos + ps * self.sin  # [dk!]
            ps_n = ps * self.cos - pc * self.sin  # [dk!]
            f = 1.5 - 0.5 * (pc_n * pc_n + ps_n * ps_n)  # ~ |phasor|^-1
            pc_n = pc_n * f
            ps_n = ps_n * f

        return o.reshape(h * dv), [P, pc_n, ps_n]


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
        MultiScaleRetention(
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
        quick_compile=True,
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
