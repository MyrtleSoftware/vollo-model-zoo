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


class GatedSlotAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 1.0,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        num_kv_heads: Optional[int] = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        num_slots: Optional[int] = None,
        elementwise_affine: Optional[bool] = True,
        gate_logit_normalizer: int = 8,
        feature_map: Literal["swish", "relu", "t2r"] = "swish",
        scale: Optional[float] = 1.0,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
        head_dim: Optional[int] = None,
    ):
        """
        FLA's Gated Slot Attention layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2409.07146

        Per head, two gated linear-attention memories over `num_slots` slots
        M, keys to slots Hk [head_k_dim, M] and slots to values
        Hv [M, head_v_dim], sharing one forget gate per slot, with a softmax
        over the slots between them:

        ```
        q, k, v = W_q x, W_k x, W_v x
        q, k    = silu(q), silu(k)
        v       = silu(v)
        g       = logsigmoid(W_f x) / gate_logit_normalizer
        a, s    = exp(g), 1 - exp(g)
        Hk      = Hk diag(a) + k s^T
        p       = softmax(Hk^T q * scale)            over the slots
        Hv      = diag(a) Hv + s v^T
        o       = Hv^T p
        y       = W_o RMSNorm(silu(cat of every head's o))
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` and `layer_idx` are not ported.
          - `norm_eps`, `use_output_gate` and `use_norm` are not ported, as
            FLA's forward does not read them.
          - `head_dim` sets the head width apart from hidden_size, which FLA
            ties the value heads to. Left unset, the layer is FLA's.

        Args:
            hidden_size:           Dimension of the input and output.
            expand_k:              head_k_dim = hidden_size * expand_k // num_heads.
            expand_v:              head_v_dim = hidden_size * expand_v //
                                   num_heads. FLA's output norm has
                                   hidden_size weights, so it must be 1 if
                                   elementwise_affine.
            num_heads:             Number of query (and value) heads.
            num_kv_heads:          Number of key/value heads, a divisor of
                                   `num_heads`. Fewer is Grouped Query
                                   Attention: head `i` reads the key, value and
                                   gate of head `i // (num_heads //
                                   num_kv_heads)`.
            use_short_conv:        Run q, k and v through causal depthwise
                                   convolutions and silu.
            conv_size:             Kernel size of the short convolutions.
            conv_bias:             Whether the short convolutions have a bias.
            num_slots:             Number of memory slots M per head (default:
                                   head_k_dim).
            elementwise_affine:    Whether the output RMSNorm has a weight.
            gate_logit_normalizer: Divides the forget gate's logsigmoid.
            feature_map:           The map phi applied to each query and key
                                   head: "swish" (silu), "relu", or "t2r"
                                   (relu(layer(x)), a learned
                                   Linear(head_k_dim, head_k_dim) shared by
                                   every head).
            scale:                 Multiplies the slot scores before the
                                   softmax; None is head_k_dim**-0.5.
            fp32:                  (zoo) Use fp32 hidden state and decay to
                                   improve accuracy.
            head_partitions:       (zoo) Split the heads into this many equal
                                   groups and run group `p`'s feature map and
                                   recurrence on core `p`, or None to leave
                                   placement to the compiler. Must divide
                                   `num_heads`, and not exceed the target
                                   config's core count.
            head_dim:              (zoo) Width of each key and value head, in
                                   place of expand_k and expand_v, or None for
                                   FLA's. The output norm then has num_heads *
                                   head_dim weights, not hidden_size.
        """
        super().__init__()

        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if head_dim is not None:
            if head_dim < 1:
                raise ValueError(f"head_dim ({head_dim}) must be positive")
            expand_k = expand_v = num_heads * head_dim / hidden_size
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
        if elementwise_affine and head_dim is None and value_dim != hidden_size:
            raise ValueError(
                f"the value dim ({value_dim}) must equal hidden_size "
                f"({hidden_size}) for the output norm's weight: use expand_v=1"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of the number of heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.num_kv_heads = num_kv_heads  # KVH
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.num_slots = self.head_k_dim if num_slots is None else num_slots  # M
        self.use_short_conv = use_short_conv
        self.gate_logit_normalizer = gate_logit_normalizer
        self.scale = self.head_k_dim**-0.5 if scale is None else scale
        self.head_partitions = head_partitions

        H, KVH = num_heads, num_kv_heads
        dk, M, dv = self.head_k_dim, self.num_slots, self.head_v_dim

        self.feature_map = _FeatureMap(feature_map, dk)

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, KVH * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, KVH * dv, bias=False)
        self.f_proj = nn.Linear(hidden_size, KVH * M, bias=False)

        if use_short_conv:
            self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.k_conv1d = _ShortConvolution(KVH * dk, conv_size, conv_bias)
            self.v_conv1d = _ShortConvolution(KVH * dv, conv_size, conv_bias)

        # One full-width norm over every head, after the cat, as FLA's g_norm.
        # FLA hard-wires its eps.
        self.g_norm = nn.RMSNorm(
            H * dv, eps=1e-5, elementwise_affine=bool(elementwise_affine)
        )
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.Hk0 = nn.Buffer(torch.zeros(H, dk, M), persistent=False)
        self.Hv0 = nn.Buffer(torch.zeros(H, M, dv), persistent=False)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_GatedSlotAttentionStep(H // P, dk, M, dv, fp32))
            for _ in range(P)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        H, KVH = self.num_heads, self.num_kv_heads
        dk, M, dv = self.head_k_dim, self.num_slots, self.head_v_dim
        h = H // len(self.scans)  # heads per group

        # The forget gate, a log-decay per slot until the step exponentiates it in fp32.
        # logsigmoid(x) / n == softplus(-x) / -n, one op fewer.
        g = F.softplus(-self.f_proj(x))  # [T KVH*M!] -logsigmoid
        g = g / -self.gate_logit_normalizer  # [T KVH*M!] log-decay

        q = self.q_proj(x)  # [T H*dk!]
        k = self.k_proj(x)  # [T KVH*dk!]
        v = self.v_proj(x)  # [T KVH*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)  # [T H*dk!]
            k = _short_conv(self.k_conv1d, k)  # [T KVH*dk!]
            v = _short_conv(self.v_conv1d, v)  # [T KVH*dv!]
        v = _silu(v)  # [T KVH*dv!]

        # Query head i reads key/value head i // (H // KVH).
        k = _repeat_heads(k, KVH, dk, H // KVH)  # [T H*dk!]
        v = _repeat_heads(v, KVH, dv, H // KVH)  # [T H*dv!]
        g = _repeat_heads(g, KVH, M, H // KVH)  # [T H*M!]

        # Each group slices its heads from the wide activations; only its
        # feature map and recurrence are pinned to its core, as the norm spans
        # every head.
        outs = []
        for p, scan in enumerate(self.scans):
            h0 = p * h
            fk = slice(h0 * dk, (h0 + h) * dk)
            fm = slice(h0 * M, (h0 + h) * M)
            fv = slice(h0 * dv, (h0 + h) * dv)
            with self._on_core(p):
                phi_q = self.feature_map(q[:, fk], h)  # [T h*dk!]
                phi_k = self.feature_map(k[:, fk], h)  # [T h*dk!]
                if self.scale != 1.0:
                    phi_q = phi_q * self.scale  # [T h*dk!]
                o: torch.Tensor = scan(
                    [phi_q, phi_k, v[:, fv], g[:, fm]],
                    [
                        self.Hk0[h0 : h0 + h],  # [h dk! M]
                        self.Hv0[h0 : h0 + h],  # [h M dv!]
                    ],
                    input_axis=[0] * 4,
                    output_axis=0,
                )  # [T h*dv!]
            outs.append(o)

        o = _silu(torch.cat(outs, dim=-1))  # [T H*dv!]
        # [T H*dv!] -> [T hidden_size!]
        return _gated_rmsnorm_linear(self.g_norm, self.o_proj, o, None)

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _GatedSlotAttentionStep(nn.Module):
    """
    One timestep of gated slot attention, for a group of h heads with states
    Hk: [h, dk!, M] and Hv: [h, M, dv!]: two gated linear-attention steps, keys
    to slots then slots to values, sharing the gate a. Both reads are from the
    old states, which keeps the state updates off the output's critical path:

    ```
    a   = exp(g),  s = 1 - a                      (a also in fp32)
    r   = q @ Hk                                  [h 1 dk!] @ [h dk! M]
    ok  = a*r + (q . k) s                         == Hk_new^T q
    u   = exp(ok - mean(ok))                      softmax's numerator
    z   = sum(u)                                  and its denominator
    r   = (a*u) @ Hv                              [h 1 M!] @ [h M dv!]
    w   = v
    o   = (r + (u . s) w) / z                     == Hv_new^T softmax(ok)
    Hk  = k 1^T + (Hk - k 1^T) diag(a)            (fp32)
    Hv  = 1 w^T + diag(a) (Hv - 1 w^T)            (fp32)
    ```

    since `Hk_new = Hk diag(a) + k s^T`, and `(Hk diag(a))^T q = a * (Hk^T q)`;
    likewise `Hv_new = diag(a) Hv + s w^T`, and `(diag(a) Hv)^T p = Hv^T (a*p)`.
    The division by z is deferred to the end, as everything before it is linear
    in `p = u / z`. With `s = 1 - a`, each update is an interpolation between
    the state and the new key or value, which needs only a's transposes, not
    s's.

    Hv's data dimension is its value lanes, so both updates broadcast k and w as
    they are and transpose only the decay a (M lanes), once per state.
    """

    @beartype
    def __init__(
        self, n_heads: int, d_key: int, n_slots: int, d_value: int, fp32: bool
    ):
        super().__init__()
        self.h, self.dk, self.M, self.dv = n_heads, d_key, n_slots, d_value
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext
        # Subtracts the mean over the slots, as one matmul: [h M!] @ [M M].
        self.center = nn.Buffer(torch.eye(n_slots) - 1 / n_slots, persistent=False)

    def forward(self, inputs: list[torch.Tensor], states: list[torch.Tensor]):
        """
        Inputs:
               q, k: [h*dk!]      feature-mapped; q pre-scaled by `scale`
                  v: [h*dv!]
                  g: [h*M!]       log-decay on the slots
             states: [Hk, Hv]
                 Hk: [h, dk!, M]
                 Hv: [h, M, dv!]

        Returns:
                  o: [h*dv!]
             states: [Hk, Hv]
        """
        h, dk, M, dv = self.h, self.dk, self.M, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        Hk, Hv = states[0], states[1]

        # e = a - 1. torch.expm1 is a bf16 op whose error is relative to e
        # itself, so 1 - a = -e keeps its precision when a is near 1, where
        # 1 - exp(g) in bf16 rounds to 0.
        e = torch.expm1(inputs[3]).view(h, M)  # [h M!]
        ar = inputs[3].exp().view(h, M)  # [h M!] the decay, for the reads
        s = -e  # [h M!]

        # The key memory: [h 1 dk!] @ [h dk! M] -> [h 1 M!]
        r = q.unsqueeze(1) @ Hk
        ok = r[:, 0] * ar + (q * k).sum(-1, keepdim=True) * s  # [h M!]
        ok = ok @ self.center  # [h M!] minus the mean
        u = ok.exp()  # [h M!] the softmax's numerator
        z = u.sum(-1, keepdim=True)  # [h 1] its denominator

        # The value memory: [h 1 M!] @ [h M dv!] -> [h 1 dv!]
        r = (u * ar).unsqueeze(1) @ Hv
        w = v  # [h dv!]
        o = (r[:, 0] + (u * s).sum(-1, keepdim=True) * w) / z  # [h dv!]

        k1 = k.unsqueeze(-1)  # [h dk! 1]
        w1 = w.unsqueeze(1)  # [h 1 dv!]
        with self.fp_context():
            # In fp32, a = 1 + e holds a decay near 1 to 2^-24, and x + (H - x)
            # a frees H once H - x is formed. In bf16, a = 1 + e would round to
            # 1 above ~0.998 and freeze H, so the update moves H by (H - x) e
            # itself.
            d = (1 + e) if self.fp32 else e  # [h M!]
            # Its transposes, by slicing the data dimension apart:
            # [h M!] -> [h 1! M] for Hk's columns, [h M 1!] for Hv's rows.
            dT = torch.stack([d[:, i : i + 1] for i in range(M)], dim=-1)
            dR = torch.stack([d[:, i : i + 1] for i in range(M)], dim=1)
            # [h dk! M] - [h dk! 1] -> [h dk! M], times [h 1! M]
            Hk = (k1 if self.fp32 else Hk) + (Hk - k1) * dT
            # [h M 1!] * ([h M dv!] - [h 1 dv!]) -> [h M dv!]
            Hv = (w1 if self.fp32 else Hv) + dR * (Hv - w1)

        return o.reshape(h * dv), [Hk, Hv]


class _FeatureMap(nn.Module):
    """
    FLA's feature maps for GSA, with FLA's submodule name: T2RFeatureMap's
    `layer` ("t2r"). Its Linear contracts the data dimension, so one weight
    serves every head, as in FLA.
    """

    @beartype
    def __init__(self, kind: Literal["swish", "relu", "t2r"], head_dim: int):
        super().__init__()
        self.kind = kind
        self.head_dim = head_dim
        if kind == "t2r":
            self.layer = nn.Linear(head_dim, head_dim, bias=False)

    def forward(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        """
        [T, heads*dim!] -> [T, heads*dim!], each head mapped alike
        """
        if self.kind == "t2r":
            x = self.layer(x.reshape(-1, heads, self.head_dim))  # [T heads dim!]
            return F.relu(x).reshape(-1, heads * self.head_dim)  # [T heads*dim!]
        if self.kind == "relu":
            return F.relu(x)
        return _silu(x)  # "swish"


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
    return _silu(x) if conv.activation == "silu" else x


def _silu(x: torch.Tensor) -> torch.Tensor:
    """
    silu(x) as x * sigmoid(x). Vollo's own silu returns 0 for |x| below ~1e-4.
    Here sigmoid is near 1/2 and the multiply keeps x's relative precision.
    While a slow decay is still filling the state, every head's read is that
    small, and F.silu would zero the output.
    """
    return x * torch.sigmoid(x)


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


def _gated_rmsnorm_linear(
    norm: nn.RMSNorm,
    linear: nn.Linear,
    x: torch.Tensor,
    gate: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    [T, dim!] -> [T, out!]: linear(norm(x) * gate), or linear(norm(x))
    without a gate, for a norm over all of x's lanes and a linear without a
    bias. The norm's rsqrt is then one scalar per step, which commutes with
    the linear, so it scales the linear's output: the linear runs beside the
    sum of squares, and only one multiply waits for the rsqrt.
    """
    dim = norm.normalized_shape[-1]
    ms = (x * x).sum(-1, keepdim=True) * (1 / dim)  # [T 1!]
    if norm.weight is not None:
        x = x * norm.weight
    if gate is not None:
        x = x * gate
    return linear(x) * torch.rsqrt(ms + norm.eps)  # [T out!]


@beartype
def instance(
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    num_slots: int,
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
        GatedSlotAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_slots=num_slots,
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
            num_slots=num_slots,
            layers=layers,
        ),
    )


SIZES = [
    # FLA's GSAConfig default of 64 slots.
    dict(hidden_size=256, num_heads=6, head_dim=32, num_slots=64, fp32=False, layers=1),
    dict(hidden_size=256, num_heads=6, head_dim=32, num_slots=64, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, num_heads=6, head_dim=64, num_slots=64, fp32=False, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, num_slots=64, fp32=True, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, num_slots=64, fp32=False, layers=2),
    dict(hidden_size=512, num_heads=6, head_dim=64, num_slots=64, fp32=True, layers=2),
    dict(
        hidden_size=1024, num_heads=12, head_dim=64, num_slots=64, fp32=False, layers=1
    ),
    dict(
        hidden_size=1024, num_heads=12, head_dim=64, num_slots=64, fp32=True, layers=1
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
