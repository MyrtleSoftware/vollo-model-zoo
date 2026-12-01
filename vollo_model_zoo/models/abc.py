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


class ABCAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 0.5,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        num_slots: Optional[int] = None,
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        use_rope: bool = True,
        use_input_gate: bool = False,
        use_output_gate: bool = True,
        use_norm: bool = True,
        clamp_min: Optional[int | float] = -32,
        clamp_max: Optional[int | float] = 32,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's ABC layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2110.02488

        Per head, with M = num_slots slots, a key memory Hk of shape
        [head_k_dim, M] and a value memory Hv of shape [M, head_v_dim]:

        ```
        q, k, v = W_q x, W_k x, W_v x
        q, k    = RoPE(q, t), RoPE(k, t)             position t, base 1e4
        s       = clamp(W_s x, clamp_min, clamp_max) slot logits [M]
        z       = logaddexp(z, s)                    running normaliser
        a, e    = exp(z_old - z), exp(s - z)         (a + e == 1)
        Hk      = Hk diag(a) + k e^T
        p       = softmax(Hk^T q * head_k_dim**-0.5) over the slots
        Hv      = diag(a) Hv + e v^T
        o       = RMSNorm(Hv^T p) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `layer_idx` is not ported.
          - `gate_low_rank_dim` and `gate_logit_normalizer` are not ported, as
            FLA's forward does not read them.
          - `elementwise_affine` is `bool`, not `bool | None`.
          - With both clamp bounds None, the slot logits are not clamped,
            where FLA raises.

        Args:
            hidden_size:           Dimension of the input and output.
            expand_k:              Total key dimension is hidden_size * expand_k.
            expand_v:              Total value dimension is
                                   hidden_size * expand_v.
            num_heads:             Number of heads; each takes an equal share
                                   of the key and value dimensions.
            use_short_conv:        Pass q, k and v through short convolutions
                                   and silu.
            conv_size:             Kernel size of the short convolutions.
            conv_bias:             Whether the short convolutions have a bias.
            num_slots:             Number of memory slots M per head (default:
                                   head_k_dim).
            elementwise_affine:    Whether the per-head output RMSNorm has a
                                   weight.
            norm_eps:              Epsilon of the per-head output RMSNorm.
            use_rope:              Apply rotary position embeddings to q and k.
            use_input_gate:        Apply silu to q, k and v.
            use_output_gate:       Gate the output with `silu(g_proj(x))`.
            use_norm:              Normalise each head's output with RMSNorm.
            clamp_min:             Lower bound on the slot logits, or None.
            clamp_max:             Upper bound on the slot logits, or None.
            fp32:                  (zoo) Use fp32 hidden state and choice
                                   activation to improve accuracy.
            head_partitions:       (zoo) Split the heads into this many equal
                                   groups and run group `p`'s recurrence on core
                                   `p`, or None to leave placement to the
                                   compiler. Must divide `num_heads`, and not
                                   exceed the target config's core count.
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
        # FLA's checks: RotaryEmbedding rotates pairs of lanes (head_k_dim
        # even), and its kernel caps the head at 256 lanes.
        if use_rope and ((key_dim // num_heads) % 2 != 0 or key_dim // num_heads > 256):
            raise ValueError(
                f"head_k_dim ({key_dim // num_heads}) must be even and at most "
                "256 with use_rope"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of the number of heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.num_slots = self.head_k_dim if num_slots is None else num_slots  # M
        self.use_short_conv = use_short_conv
        self.use_input_gate = use_input_gate
        self.use_output_gate = use_output_gate
        self.use_norm = use_norm
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.use_rope = use_rope
        self.head_partitions = head_partitions

        H, dk, M, dv = num_heads, self.head_k_dim, self.num_slots, self.head_v_dim

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, H * dv, bias=False)
        if use_output_gate:
            self.g_proj = nn.Linear(hidden_size, H * dv, bias=False)
        self.s_proj = nn.Linear(hidden_size, H * M, bias=False)
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        if use_short_conv:
            self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.k_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
            self.v_conv1d = _ShortConvolution(H * dv, conv_size, conv_bias)

        if use_norm:
            # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv).
            self.g_norm = nn.RMSNorm(
                dv, eps=norm_eps, elementwise_affine=elementwise_affine
            )

        # Constants: persistent=False keeps them out of the state dict.
        self.Nk0 = nn.Buffer(torch.zeros(H, dk, M), persistent=False)
        self.Nv0 = nn.Buffer(torch.zeros(H, M, dv), persistent=False)
        self.Z0 = nn.Buffer(torch.zeros(H, M), persistent=False)
        # FLA's logcumsumexp starts from -inf, so the first step's a is 0.
        self.m0 = nn.Buffer(torch.full((H, M), -torch.inf), persistent=False)
        # RoPE's phase at position 0: cos 0 and sin 0 on every key lane.
        self.cos0 = nn.Buffer(torch.ones(dk), persistent=False)
        self.sin0 = nn.Buffer(torch.zeros(dk), persistent=False)

        # Bounded logits need no running maximum: their exps lie in [e^-64,
        # e^64], and Z, a sum of T of them, stays in range.
        self.bounded = (
            clamp_min is not None
            and clamp_max is not None
            and -64 <= clamp_min
            and clamp_max <= 64
        )

        # FLA's constant: RotaryEmbedding's angle per pair of key lanes
        # (i, i + dk/2) for one step.
        theta = None
        if use_rope:
            theta = 10000.0 ** -(torch.arange(0, dk, 2, dtype=torch.float) / dk)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_ABCStep(H // P, dk, M, dv, theta, fp32, self.bounded))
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
        dk, M, dv = self.head_k_dim, self.num_slots, self.head_v_dim
        h = self.num_heads // len(self.scans)  # heads per group

        # The slot logits, clamped on the projection itself, before any slicing.
        s = self.s_proj(x)  # [T H*M!]
        if self.clamp_min is not None or self.clamp_max is not None:
            s = torch.clamp(s, min=self.clamp_min, max=self.clamp_max)  # [T H*M!]
        q = self.q_proj(x)  # [T H*dk!]
        k = self.k_proj(x)  # [T H*dk!]
        v = self.v_proj(x)  # [T H*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)  # [T H*dk!]
            k = _short_conv(self.k_conv1d, k)  # [T H*dk!]
            v = _short_conv(self.v_conv1d, v)  # [T H*dv!]
        if self.use_input_gate:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        if self.use_output_gate:
            g = F.silu(self.g_proj(x))  # [T H*dv!]

        # Each group slices its heads from the wide activations; only its
        # recurrence, norm and gate are pinned to its core.
        outs = []
        for p, scan in enumerate(self.scans):
            h0 = p * h
            fk = slice(h0 * dk, (h0 + h) * dk)
            fm = slice(h0 * M, (h0 + h) * M)
            fv = slice(h0 * dv, (h0 + h) * dv)
            with self._on_core(p):
                states = [
                    self.Nk0[h0 : h0 + h],  # [h dk M!]
                    self.Nv0[h0 : h0 + h],  # [h M dv!]
                    self.Z0[h0 : h0 + h],  # [h M!]
                ]
                if not self.bounded:
                    states.append(self.m0[h0 : h0 + h])  # [h M!]
                if self.use_rope:
                    states += [self.cos0, self.sin0]  # [dk!]
                o: torch.Tensor = scan(
                    [q[:, fk], k[:, fk], v[:, fv], s[:, fm]],
                    states,
                    input_axis=[0] * 4,
                    output_axis=0,
                )  # [T h*dv!]
                gate = g[:, fv] if self.use_output_gate else None  # [T h*dv!]
                if self.use_norm:
                    o = _gated_rmsnorm(self.g_norm, o, gate, h, dv)  # [T h*dv!]
                elif gate is not None:
                    # FLA gates the output alone when there is no norm.
                    o = o * gate  # [T h*dv!]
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


class _ABCStep(nn.Module):
    """
    One timestep of ABC for a group of h heads: the unnormalised memories Nk:
    [h, dk, M!] and Nv: [h, M, dv!], their normaliser Z: [h, M!], the running
    maximum m: [h, M!] of the slot logits s, and RoPE's phase C, S: [dk!] at
    this position t. The output reads the old memories, which keeps their
    updates off its critical path:

    ```
    m_new = max(m, s)                              (fp32)
    a     = exp(m - m_new)                         (fp32)
    e     = exp(s - m_new)                         (fp32)
    Z     = a Z + e                                (fp32)
    qk    = (q . k) dk**-0.5                       == q' . k'
    q'    = RoPE(q, t) dk**-0.5
    qNk   = a (q' @ Nk)                            [h 1 dk!] @ [h dk M!]
    logit = (qNk + qk e) / Z                       == Hk_new^T q'
    u     = exp(logit)                             softmax's numerator
    uNv   = (u a / Z) @ Nv                         [h 1 M!] @ [h M dv!]
    o     = (uNv + (u . e / Z) v) / sum(u)         == Hv_new^T softmax(logit)
    k'    = RoPE(k, t)                             (fp32)
    Nk    = Nk diag(a) + k' e^T                    (fp32)
    Nv    = diag(a) Nv + e v^T                     (fp32)
    C, S  = RoPE's phase at t + 1                  (fp32, always)
    ```

    since `Hk_new = (Nk diag(a) + k' e^T) diag(1/Z)`, so
    `Hk_new^T q' = (a (Nk^T q') + (q' . k') e) / Z`; likewise for Hv_new. A
    rotation keeps dot products, so qk is taken from q and k before RoPE, and
    the scale rides on the phase rather than on q. Without RoPE,
    `q' = q dk**-0.5` and `k' = k`; with `bounded` logits there is no m, and a
    is 1.

    RoPE rotates each pair of key lanes (i, i + dk/2) by t theta_i: with
    swap(x) the halves of x swapped, `C = [cos, cos](t theta)` and
    `S = [-sin, sin](t theta)`, `RoPE(x, t) = C * x + S * swap(x)`. The phase
    turns by theta lane-wise in the same way, then a Newton step for
    `1 / |(C, S)|` puts it back on the unit circle.

    Each memory's data dimension is its second axis, the slots of Nk and the
    value lanes of Nv, so the outer products transpose k' (dk lanes) and e
    (M lanes), and neither read contracts a data dimension.
    """

    @beartype
    def __init__(
        self,
        n_heads: int,
        d_key: int,
        n_slots: int,
        d_value: int,
        theta: Optional[torch.Tensor],
        fp32: bool,
        bounded: bool,
    ):
        super().__init__()
        self.bounded = bounded
        self.h, self.dk, self.M, self.dv = n_heads, d_key, n_slots, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext
        self.rope = theta is not None

        if theta is not None:
            dk = self.dk
            cos, sin = torch.cos(theta), torch.sin(theta)  # [dk/2]
            # One step of the phase: C' = C * cos_th + S * sin_th and
            # S' = S * cos_th - C * sin_th, lane-wise.
            self.cos_th = nn.Buffer(torch.cat([cos, cos]), persistent=False)
            self.sin_th = nn.Buffer(torch.cat([sin, -sin]), persistent=False)
            # x @ swap == swap(x), the halves of the key lanes swapped.
            lane = torch.arange(dk)
            swap = torch.zeros(dk, dk)
            swap[(lane + dk // 2) % dk, lane] = 1.0
            self.swap = nn.Buffer(swap, persistent=False)  # [dk dk]

    def forward(self, inputs: list[torch.Tensor], states: list[torch.Tensor]):
        """
        Inputs:
               q, k: [h*dk!]      neither scaled nor rotated
                  v: [h*dv!]
                  s: [h*M!]       clamped slot logits
             states: [Nk, Nv, Z, m, C, S]: m only if not bounded, C and S
                     only with RoPE, always last
                 Nk: [h, dk, M!]
                 Nv: [h, M, dv!]
                  Z: [h, M!]
                  m: [h, M!]
               C, S: [dk!]

        Returns:
                  o: [h*dv!]
             states: [Nk, Nv, Z, m, C, S], as given
        """
        h, dk, M, dv = self.h, self.dk, self.M, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        s = inputs[3].view(h, M)  # [h M!]
        Nk, Nv, Z = states[0], states[1], states[2]
        # FLA's kernel scales q by dk**-0.5.
        scale = dk**-0.5

        with self.fp_context():
            if self.bounded:
                a = None  # 1
                e = s.exp()  # [h M!]
                Z = Z + e  # [h M!]
            else:
                m = states[3]
                m_new = torch.maximum(m, s)  # [h M!]
                a = (m - m_new).exp()  # [h M!]
                e = (s - m_new).exp()  # [h M!]
                Z = a * Z + e  # [h M!]

        # Off the critical path: everything the output needs from Z.
        inv_Z = 1 / Z  # [h M!]
        a_Z = inv_Z if a is None else a * inv_Z  # [h M!]
        e_Z = e * inv_Z  # [h M!]

        qk = (q * k).sum(-1, keepdim=True) * scale  # [h 1]
        if self.rope:
            C, S = states[-2], states[-1]
            q = (C * scale) * q + (S * scale) * (q @ self.swap)  # [h dk!]
        else:
            q = q * scale  # [h dk!]

        qNk = q.unsqueeze(1) @ Nk  # [h 1 dk!] @ [h dk M!] -> [h 1 M!]
        qNk = qNk[:, 0] if a is None else a * qNk[:, 0]  # [h M!]
        logit = (qNk + qk * e) * inv_Z  # [h M!]
        u = logit.exp()  # [h M!]
        # [h 1 M!] @ [h M dv!] -> [h 1 dv!]
        uNv = (u * a_Z).unsqueeze(1) @ Nv
        o = uNv[:, 0] + (u * e_Z).sum(-1, keepdim=True) * v  # [h dv!]
        o = o / u.sum(-1, keepdim=True)  # [h dv!]

        if self.rope:
            k_swap = k @ self.swap  # [h dk!], a matmul, so outside fp_context
        with self.fp_context():
            if self.rope:
                k = C * k + S * k_swap  # [h dk!]
            # The transposes, k: [h dk!] -> [h dk 1!] and e: [h M!] -> [h M 1!],
            # by slicing the data dimension apart, so that the outer products
            # are broadcast multiplies.
            kT = torch.stack([k[:, i : i + 1] for i in range(dk)], dim=1)
            eT = torch.stack([e[:, i : i + 1] for i in range(M)], dim=1)
            if a is not None:
                # The slot decay, of Nk's lanes and of Nv's rows (transposed).
                aT = torch.stack([a[:, i : i + 1] for i in range(M)], dim=1)
                Nk = Nk * a.unsqueeze(1)  # [h dk M!] * [h 1 M!]
                Nv = Nv * aT  # [h M dv!] * [h M 1!]
            # [h dk M!] + [h dk 1!] * [h 1 M!] -> [h dk M!]
            Nk = Nk + kT * e.unsqueeze(1)
            # [h M dv!] + [h M 1!] * [h 1 dv!] -> [h M dv!]
            Nv = Nv + eT * v.unsqueeze(1)

        states = [Nk, Nv, Z] + ([] if self.bounded else [m_new])
        if self.rope:
            with vollo_torch.Fp32Activations():
                C, S = (
                    C * self.cos_th + S * self.sin_th,
                    S * self.cos_th - C * self.sin_th,
                )  # [dk!]
                norm = 1.5 - 0.5 * (C * C + S * S)  # ~ 1 / |(C, S)|
                states += [C * norm, S * norm]
        return o.reshape(h * dv), states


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


@beartype
def instance(
    hidden_size: int,
    num_heads: int,
    expand_k: int | float,
    expand_v: int | float,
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
        ABCAttention(
            hidden_size=hidden_size,
            expand_k=expand_k,
            expand_v=expand_v,
            num_heads=num_heads,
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
            expand_k=expand_k,
            expand_v=expand_v,
            num_slots=num_slots,
            layers=layers,
        ),
    )


SIZES = [
    # FLA's ABCConfig default of 64 slots.
    dict(
        hidden_size=256,
        num_heads=6,
        expand_k=192 / 256,
        expand_v=192 / 256,
        num_slots=64,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=256,
        num_heads=6,
        expand_k=192 / 256,
        expand_v=192 / 256,
        num_slots=64,
        fp32=True,
        layers=1,
    ),
    # ~1M parameters baseline
    dict(
        hidden_size=448,
        num_heads=6,
        expand_k=172032 / 448 / 448,
        expand_v=172032 / 448 / 448,
        num_slots=64,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=448,
        num_heads=6,
        expand_k=172032 / 448 / 448,
        expand_v=172032 / 448 / 448,
        num_slots=64,
        fp32=True,
        layers=1,
    ),
    dict(
        hidden_size=448,
        num_heads=6,
        expand_k=172032 / 448 / 448,
        expand_v=172032 / 448 / 448,
        num_slots=64,
        fp32=False,
        layers=2,
    ),
    dict(
        hidden_size=448,
        num_heads=6,
        expand_k=172032 / 448 / 448,
        expand_v=172032 / 448 / 448,
        num_slots=64,
        fp32=True,
        layers=2,
    ),
    dict(
        hidden_size=1024,
        num_heads=12,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
        num_slots=64,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=1024,
        num_heads=12,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
        num_slots=64,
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
