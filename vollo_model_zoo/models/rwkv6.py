# /// script
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

import math
from contextlib import nullcontext
from typing import Literal, Optional

import torch
import vollo_compiler
import vollo_torch
from beartype import beartype
from tabulate import tabulate
from torch import nn


class RWKV6Attention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 0.5,
        expand_v: int | float = 1.0,
        num_heads: int = 4,
        gate_fn: Literal["swish", "silu", "sigmoid"] = "swish",
        proj_low_rank_dim: int = 32,
        gate_low_rank_dim: int = 64,
        elementwise_affine: Optional[bool] = True,
        norm_eps: float = 1e-5,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's RWKV-6 time-mixing layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2404.05892

        Each projection reads its own data-dependent mix ("ddlerp") of the
        token and the one before it. Then per head, with a state S of shape
        [head_k_dim, head_v_dim]:

        ```
        d                = x_{t-1} - x_t                  (x_{-1} = 0)
        m_c              = x_bias_c + W2_c tanh(W1 (x + mu d))
                                                for c = r, w, k, v, g
        q, w, k, v, gate = W_c (x + m_c d)                (W_w a tanh LoRA)
        g                = -exp(w)                        log-decay, per key
        o                = S^T q + (q . (u*k)) v          u: the bonus
        S                = exp(g) S + k v^T
        y                = W_o (GroupNorm(o) * silu(gate))
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx` and `fuse_norm` are not ported.
          - `gate_fn` is limited to swish (== silu) and sigmoid.
          - `x_proj.2` holds its weight as [5, hidden_size, proj_low_rank_dim];
            a load hook converts FLA's [hidden_size, 5 * proj_low_rank_dim].
          - `bonus` and the first LoRA Linears start random, where FLA's start
            at zero.

        Args:
            hidden_size:        Dimension of the input and output.
            expand_k:           key_dim = hidden_size * expand_k, split over
                                the heads (head_k_dim = key_dim / num_heads).
            expand_v:           value_dim = hidden_size * expand_v, likewise.
            num_heads:          Number of heads.
            gate_fn:            Output gate activation: "swish" (== "silu")
                                or "sigmoid".
            proj_low_rank_dim:  Rank of the shared ddlerp projection `x_proj`.
            gate_low_rank_dim:  Rank of the decay's tanh LoRA `w_proj`.
            elementwise_affine: Whether the per-head output GroupNorm has a
                                weight and bias.
            norm_eps:           Epsilon of the per-head output GroupNorm.
            fp32:               (zoo) Use fp32 hidden state and decay to improve
                                accuracy.
            head_partitions:    (zoo) Split the heads into this many equal
                                groups and run group `p`'s recurrence on core
                                `p`, or None to leave placement to the
                                compiler. Must divide the number of heads, and
                                not exceed the target config's core count.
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
                f"of the number of heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_k_dim = key_dim // num_heads  # dk
        self.head_v_dim = value_dim // num_heads  # dv
        self.gate_fn = gate_fn
        self.head_partitions = head_partitions

        H, D, dk, dv = num_heads, hidden_size, self.head_k_dim, self.head_v_dim
        R = proj_low_rank_dim

        self.x_proj = nn.Sequential(
            _LerpLinear(D, 5 * R),
            nn.Tanh(),
            _XProjOut(R, D),
        )
        self.x_bias = nn.Parameter(torch.zeros(5, D))

        self.r_proj = _DDLerpLinear(D, H * dk)
        self.w_proj = _DDLerpLinear(D, H * dk, low_rank_dim=gate_low_rank_dim)
        self.k_proj = _DDLerpLinear(D, H * dk)
        self.v_proj = _DDLerpLinear(D, H * dv)
        self.g_proj = _DDLerpLinear(D, H * dv)
        # FLA's bonus is zeros: see "Differences from FLA".
        self.bonus = nn.Parameter(torch.rand(H, dk))

        self.g_norm = _GroupNorm(H, dv, norm_eps, elementwise_affine)
        self.o_proj = nn.Linear(H * dv, D, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.x0 = nn.Buffer(torch.zeros(D), persistent=False)
        # v @ center subtracts each head's mean from its lanes.
        center = torch.block_diag(*[torch.eye(dv) - 1 / dv] * H)
        self.center = nn.Buffer(center, persistent=False)
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)

        self.shift = vollo_torch.nn.Scan(_TokenShiftStep())

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_RWKV6Step(H // P, dk, dv, fp32)) for _ in range(P)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scans, which stream over T.
        Below, K = H*dk and V = H*dv.
        """
        H, dk, dv = self.num_heads, self.head_k_dim, self.head_v_dim
        h = H // len(self.scans)  # heads per group

        # The token shift, x_{t-1} - x_t with x_{-1} = 0.
        shifted = self.shift(x, self.x0, input_axis=0, output_axis=0)  # [T D!]
        delta = shifted - x  # [T D!]

        # ddlerp: one data-dependent mix per projection, in the order
        # m[:, 0..4] = r, w, k, v, g.
        m = self.x_proj[1](self.x_proj[0](x, delta))  # [T 5R!]
        m = self.x_proj[2](m) + self.x_bias  # [T 5 D!]

        q = self.r_proj(x, m[:, 0], delta)  # [T K!] FLA's r, the query
        w = self.w_proj(x, m[:, 1], delta)  # [T K!]
        k = self.k_proj(x, m[:, 2], delta)  # [T K!]
        v = self.v_proj(x, m[:, 3], delta)  # [T V!]
        v = v @ self.center  # [T V!] @ [V! V] -> [T V!] less each head's mean

        # The bonus u weights the current token's own key: (q . (u*k)) v.
        uk = k.reshape(-1, H, dk) * self.bonus  # [T H dk!]
        uk = uk.reshape(-1, H * dk)  # [T K!]

        # The log-decay of each key lane, kept a log until the step's fp32 exp.
        g = -torch.exp(w)  # [T K!]

        gate = self.g_proj(x, m[:, 4], delta)  # [T V!]
        if self.gate_fn == "sigmoid":
            gate = torch.sigmoid(gate)
        else:
            gate = _silu(gate)

        # Only the recurrence and the per-head norm are pinned to a core; the
        # modules above stay FLA-shaped whatever the partitioning.
        outs = []
        for p, scan in enumerate(self.scans):
            h0 = p * h
            fk = slice(h0 * dk, (h0 + h) * dk)
            fv = slice(h0 * dv, (h0 + h) * dv)
            with self._on_core(p):
                o: torch.Tensor = scan(
                    [q[:, fk], k[:, fk], v[:, fv], g[:, fk], uk[:, fk]],
                    self.S0[h0 : h0 + h],  # [h dk! dv]
                    input_axis=[0] * 5,
                    output_axis=0,
                )  # [T h*dv!]
                # The GroupNorm's per-head part: norm(o) * gate, an RMSNorm
                # as o has zero mean per head.
                o = _gated_rmsnorm(self.g_norm.norm, o, gate[:, fv], h, dv)
            outs.append(o)  # [T h*dv!]

        # Its affine: (norm * weight + bias) * gate
        #          == (norm * gate) * weight + bias * gate.
        o = self.g_norm(torch.cat(outs, dim=-1), gate)  # [T V!]
        return self.o_proj(o)  # [T D!]

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _RWKV6Step(nn.Module):
    """
    One timestep of RWKV-6's recurrence, for a group of h heads with state S:
    [h, dk!, dv]. The read is from the old state, undecayed, as FLA's kernel
    computes it, which keeps the state update off the output's path:

    ```
    a   = exp(g)                                  (fp32)
    r   = q @ S                                   [h 1 dk!] @ [h dk! dv]
    o   = r + (q . uk) v                          uk = bonus * k
    S   = a * S + k v^T                           (fp32)
    ```

    v arrives centred per head, so S's rows and o have zero mean.

    The key lanes are the state's data dimension: the decay is per key lane, so
    it multiplies the state as it arrives, [h dk! 1], and only v is transposed.
    The value-lane layout [h, dk, dv!] would transpose both k and the decay,
    2 * dk lanes against dv.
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
               q, k: [h*dk!]
                  v: [h*dv!]       less each head's mean
                  g: [h*dk!]       log-decay of each key lane
                 uk: [h*dk!]       the bonus times k
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        uk = inputs[4].view(h, dk)  # [h dk!]

        a, _ = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]

        # [h 1 dk!] @ [h dk! dv] -> [h 1 dv!]
        r = q.unsqueeze(1) @ S
        o = r[:, 0] + (q * uk).sum(-1, keepdim=True) * v  # [h dv!]

        with self.fp_context():
            # The one transpose, v: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that v is converted once, not per slice.
            vT = torch.stack([v[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! 1] * [h dk! dv] + [h dk! 1] * [h 1! dv] -> [h dk! dv]
            S = a.unsqueeze(-1) * S + k.unsqueeze(-1) * vT

        return o.reshape(h * dv), S


class _TokenShiftStep(nn.Module):
    """
    RWKV's token shift as a Scan whose state is the previous token: outputs
    x_{t-1} and carries x_t.
    """

    def forward(self, x: torch.Tensor, prev: torch.Tensor):
        return prev, x  # [D!], [D!]


class _LerpLinear(nn.Module):
    """
    FLA's LerpLinear: linear(x + delta * mu), with a learnt mix mu.
    """

    @beartype
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        self.mu = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self.linear(x + delta * self.mu)


class _DDLerpLinear(nn.Module):
    """
    FLA's DDLerpLinear: linear(x + delta * mu), with a data-dependent mix mu,
    and a tanh LoRA in place of the Linear if `low_rank_dim` is given.
    """

    @beartype
    def __init__(
        self, input_dim: int, output_dim: int, low_rank_dim: Optional[int] = None
    ):
        super().__init__()
        if low_rank_dim is None:
            self.linear = nn.Linear(input_dim, output_dim, bias=False)
        else:
            self.linear = _LoRA(input_dim, output_dim, low_rank_dim, nn.Tanh())

    def forward(
        self, x: torch.Tensor, mu: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        return self.linear(x + delta * mu)


class _LoRA(nn.Module):
    """
    FLA's LoRA, `fla.layers.rwkv6.LoRA`: Linear, activation, Linear, keeping
    FLA's `lora.0` / `lora.2` keys.
    """

    @beartype
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        low_rank_dim: int,
        activation: nn.Module,
        bias: bool = True,
    ):
        super().__init__()
        self.lora = nn.Sequential(
            nn.Linear(input_dim, low_rank_dim, bias=False),
            activation,
            nn.Linear(low_rank_dim, output_dim, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora(x)


class _XProjOut(nn.Module):
    """
    The second stage of FLA's `x_proj`, an nn.Linear(5 * R, D) that FLA's
    einsum applies as five blocks, Linear(R, D) on each fifth of its input:
    [T, 5R!] -> [T, 5, D!]. The blocks are held already split, as `weight`
    [5, D, R], because a weight cannot be viewed in `forward`; a load hook
    converts FLA's [D, 5R].
    """

    @beartype
    def __init__(self, low_rank_dim: int, output_dim: int):
        super().__init__()
        self.low_rank_dim = low_rank_dim
        # The default initialisation of FLA's nn.Linear(5R, D), whose fan-in is 5R.
        bound = (5 * low_rank_dim) ** -0.5
        self.weight = nn.Parameter(
            torch.empty(5, output_dim, low_rank_dim).uniform_(-bound, bound)
        )
        self.register_load_state_dict_pre_hook(self._load_fla_weight)

    @staticmethod
    def _load_fla_weight(_module, state_dict, prefix, *_hook_args):
        W = state_dict.get(prefix + "weight")
        if W is not None and W.dim() == 2:  # FLA's [D, 5R]
            state_dict[prefix + "weight"] = W.view(W.shape[0], 5, -1).transpose(0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [5 D R] @ [T 5 R! 1] -> [T 5 D! 1]
        x = self.weight @ x.reshape(-1, 5, self.low_rank_dim, 1)
        return x.squeeze(-1)  # [T 5 D!]


class _GroupNorm(nn.Module):
    """
    FLA's output GroupNorm, one group per head, with the gate, split in two:
    each group of heads runs `_gated_rmsnorm(norm, ...)` on its own core (an
    RMSNorm, as the layer centres each head's input), and `forward` applies
    FLA's per-channel affine (keys `weight`, `bias`) to the concatenation,
    since a parameter cannot be sliced per group in forward.
    """

    @beartype
    def __init__(
        self, heads: int, dim: int, eps: float, elementwise_affine: Optional[bool]
    ):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=eps, elementwise_affine=False)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(heads * dim))
            self.bias = nn.Parameter(torch.zeros(heads * dim))
        else:
            self.weight = self.bias = None

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        x: [T, heads*dim!], norm * gate; gate: [T, heads*dim!] ->
        [T, heads*dim!], (norm * weight + bias) * gate.
        """
        if self.weight is None:
            return x
        return x * self.weight + self.bias * gate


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


def _silu(x: torch.Tensor) -> torch.Tensor:
    """
    silu(x) as x * sigmoid(x). Vollo's own silu returns 0 for |x| below ~1e-4.
    Here sigmoid is near 1/2 and the multiply keeps x's relative precision. A
    stacked layer's input can be small enough that most of the output gate
    falls in that range.
    """
    return x * torch.sigmoid(x)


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
    expand_k: int | float,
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
        RWKV6Attention(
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
            num_heads=num_heads,
            expand_k=expand_k,
            expand_v=expand_v,
            layers=layers,
        ),
    )


SIZES = [
    dict(
        hidden_size=256,
        num_heads=6,
        expand_k=192 / 256,
        expand_v=192 / 256,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=256,
        num_heads=6,
        expand_k=192 / 256,
        expand_v=192 / 256,
        fp32=True,
        layers=1,
    ),
    # ~1M parameters baseline
    dict(
        hidden_size=416,
        num_heads=6,
        expand_k=159744 / 416 / 416,
        expand_v=159744 / 416 / 416,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=416,
        num_heads=6,
        expand_k=159744 / 416 / 416,
        expand_v=159744 / 416 / 416,
        fp32=True,
        layers=1,
    ),
    dict(
        hidden_size=416,
        num_heads=6,
        expand_k=159744 / 416 / 416,
        expand_v=159744 / 416 / 416,
        fp32=False,
        layers=2,
    ),
    dict(
        hidden_size=416,
        num_heads=6,
        expand_k=159744 / 416 / 416,
        expand_v=159744 / 416 / 416,
        fp32=True,
        layers=2,
    ),
    dict(
        hidden_size=1024,
        num_heads=12,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=1024,
        num_heads=12,
        expand_k=768 / 1024,
        expand_v=768 / 1024,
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
