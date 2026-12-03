# /// script
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

from contextlib import nullcontext
from typing import Literal, Optional

import torch
import torch.nn.functional as F
import vollo_compiler
import vollo_torch
from beartype import beartype
from tabulate import tabulate
from torch import nn


class YOCOGatedRetention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 32,
        rope_theta: int | float = 10000.0,
        rope_inv_freq: Literal["fla", "yoco"] = "fla",
        gate_logit_normalizer: int | float = 16.0,
        norm_eps: float = 1e-6,
        *,
        head_dim: Optional[int] = None,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's YOCO self-decoder layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2405.05254

        Per head, with a state S of shape [head_dim, head_dim]:

        ```
        q, k, v = W_q x, W_k x, W_v x
        q, k    = RoPE(q, t), RoPE(k, t)             interleaved pairs of lanes
        g       = logsigmoid(W_gk x) / gate_logit_normalizer
        S       = exp(g) S + k v^T
        o       = RMSNorm(S^T q * head_dim**-0.5) * silu(W_g x)
        y       = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx`, `fuse_norm` and `max_position_embeddings` are
            not ported.

        Args:
            hidden_size:            Dimension of the input and output.
            num_heads:              Number of heads, each head_dim wide, as
                                    both its key and value dimension.
            rope_theta:             RoPE's base.
            rope_inv_freq:          RoPE's angles: "fla", theta**(-2i/head_dim),
                                    or "yoco", theta**-linspace(0, 1,
                                    head_dim/2).
            gate_logit_normalizer:  Divides the log-decay; larger is slower.
            norm_eps:               Epsilon of the per-head output RMSNorm.
            head_dim:               (zoo) Width of each head, even, or None
                                    for FLA's hidden_size / num_heads. When
                                    set, the q/k/v and output-gate projections
                                    map hidden_size to num_heads * head_dim,
                                    and o_proj maps that back to hidden_size.
            fp32:                   (zoo) Use fp32 hidden state, decay and RoPE
                                    to improve accuracy.
            head_partitions:        (zoo) Split the heads into this many
                                    equal groups and run group `p`'s q/k/v,
                                    recurrence and output norm on core `p`, or
                                    None to leave placement to the compiler.
                                    Must divide `num_heads`, and not exceed
                                    the target config's core count.
        """
        super().__init__()

        # FLA's checks: the heads split hidden_size evenly, and RotaryEmbedding
        # rotates pairs of lanes (head_dim even).
        if head_dim is None:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    f"hidden_size ({hidden_size}) must be a multiple of "
                    f"num_heads ({num_heads})"
                )
            head_dim = hidden_size // num_heads
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be positive and even")
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_dim = head_dim  # dk = dv
        self.gate_logit_normalizer = gate_logit_normalizer
        self.head_partitions = head_partitions

        H, dk = num_heads, self.head_dim

        # FLA's YOCORotaryEmbedding: the angle of each pair of lanes, for one step.
        if rope_inv_freq == "fla":
            exponent = torch.arange(0, dk, 2, dtype=torch.float) / dk
        else:
            exponent = torch.linspace(0, 1, dk // 2, dtype=torch.float)
        theta = 1.0 / rope_theta**exponent  # [dk/2]

        # The groups hold FLA's q/k/v projections, split by rows.
        P = head_partitions or 1
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=H // P,
                head_dim=dk,
                theta=theta,
                fp32=fp32,
            )
            for _ in range(P)
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        self.g_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.gk_proj = nn.Linear(hidden_size, H, bias=False)
        self.o_proj = nn.Linear(H * dk, hidden_size, bias=False)

        # FLA's FusedRMSNormGated(head_dim), with no weight.
        self.o_norm = nn.RMSNorm(dk, eps=norm_eps, elementwise_affine=False)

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

        gate = F.silu(self.g_proj(x))  # [T H*dv!]

        # Each group takes its heads' lanes of g and gate, on its own core.
        n = self.num_heads * self.head_dim // len(self.groups)
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # [T H/P*dv!]
                o: torch.Tensor = group(
                    x,
                    g[:, p * n : (p + 1) * n],
                    gate[:, p * n : (p + 1) * n],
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
    A group of heads: their q/k/v projections, recurrence and output norm,
    which is what one core runs under `head_partitions`. The submodules carry
    FLA's names, and hold the group's rows of FLA's tensors.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        theta: torch.Tensor,
        fp32: bool,
    ):
        super().__init__()
        self.num_heads = num_heads  # h
        self.head_dim = head_dim  # dk = dv

        h, dk = num_heads, head_dim

        self.q_proj = nn.Linear(hidden_size, h * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, h * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, h * dk, bias=False)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_GatedRetentionStep(h, theta, dk, fp32))
        self.S0 = nn.Buffer(torch.zeros(h, dk, dk), persistent=False)
        # RoPE's phasor at t = 0: cos 0 on every key lane, sin 0 (see the step).
        self.pc0 = nn.Buffer(torch.ones(dk), persistent=False)
        self.ps0 = nn.Buffer(torch.zeros(dk), persistent=False)

    def forward(
        self, x: torch.Tensor, g: torch.Tensor, gate: torch.Tensor, o_norm: nn.RMSNorm
    ) -> torch.Tensor:
        """
        Inputs:
               x: [T, hidden_size!]
               g: [T, h*dk!]   log-decay, spread over the key lanes
            gate: [T, h*dv!]   the output gate, silu(W_g x)
        Output:
               o: [T, h*dv!]   normalised and gated, ready for o_proj
        """
        h, dk = self.num_heads, self.head_dim
        dv = dk

        q = self.q_proj(x)  # [T h*dk!]
        k = self.k_proj(x)  # [T h*dk!]
        v = self.v_proj(x)  # [T h*dv!]
        q = q * dk**-0.5  # [T h*dk!]

        o: torch.Tensor = self.scan(
            [q, k, v, g],
            [self.S0, self.pc0, self.ps0],  # [h dk! dv], [dk!]
            input_axis=[0] * 4,
            output_axis=0,
        )  # [T h*dv!]
        o = _gated_rmsnorm(o_norm, o, gate, h, dv)  # [T h*dv!]
        return o


class _GatedRetentionStep(nn.Module):
    """
    One timestep of gated retention with RoPE, for a group of h heads with state
    S: [h, dk!, dv] and RoPE's phasor at the current position on the key lanes
    (dk!), pc = cos(t theta_i) on lanes 2i and 2i + 1, and ps = -sin(t theta_i)
    on lane 2i, +sin(t theta_i) on lane 2i + 1. The phasor advances one rotation
    per step and is renormalised, so rounding cannot grow it over an unbounded
    stream. The read is from the old state, which keeps the state update off the
    output's critical path:

    ```
    a      = exp(g)                                 (fp32)
    q~, k~ = q pc + swap_pairs(q) ps, likewise k    RoPE at t
    o      = (a q~)^T S + (q . k) v                 == S_new^T q~
    S      = a S + k~ v^T                           (fp32)
    ```

    since `q~ . k~ = q . k`: q and k turn through the same angles.

    With fp32, the read takes its own bf16 exp(g), so it waits for neither the
    fp32 exp nor a conversion from fp32.
    """

    @beartype
    def __init__(self, n_heads: int, theta: torch.Tensor, d_value: int, fp32: bool):
        super().__init__()
        self.h, self.dk, self.dv = n_heads, 2 * len(theta), d_value
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

        dk = self.dk
        cos, sin = torch.cos(theta), torch.sin(theta)  # [dk/2]
        self.cos = nn.Buffer(cos.repeat_interleave(2), persistent=False)  # [dk]
        self.sin = nn.Buffer(
            torch.stack([sin, -sin], dim=-1).reshape(dk), persistent=False
        )  # [dk]
        # x @ W swaps each pair of lanes (2i, 2i + 1).
        lane = torch.arange(dk)
        W = torch.zeros(dk, dk)
        W[lane ^ 1, lane] = 1
        self.swap_pairs = nn.Buffer(W, persistent=False)  # [dk dk]

    def forward(self, inputs: list[torch.Tensor], states: list[torch.Tensor]):
        """
        Inputs:
               q, k: [h*dk!]   q pre-scaled by dk**-0.5; neither rotated
                  v: [h*dv!]
                  g: [h*dk!]   log-decay on the key lanes
             states: S: [h, dk!, dv], pc, ps: [dk!]

        Returns:
                  o: [h*dv!]
             states: S, then the phasor advanced one step
        """
        h, dk, dv = self.h, self.dk, self.dv
        S, pc, ps = states[0], states[1], states[2]
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]

        a, a_read = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]

        q_sw = (q.unsqueeze(1) @ self.swap_pairs)[:, 0]  # [h dk!]
        k_sw = (k.unsqueeze(1) @ self.swap_pairs)[:, 0]  # [h dk!]
        q_r = q * pc + q_sw * ps  # [h dk!]
        r = (q_r * a_read).unsqueeze(1) @ S  # [h 1 dk!] @ [h dk! dv] -> [h 1 dv!]
        w = v  # [h dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * w  # [h dv!]

        with self.fp_context():
            # The one transpose, w: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[:, i : i + 1] for i in range(dv)], dim=-1)
            k_r = k * pc + k_sw * ps  # [h dk!]
            S = a.unsqueeze(-1) * S + k_r.unsqueeze(-1) * wT  # [h dk! dv]
            pc_n = pc * self.cos + ps * self.sin  # [dk!]
            ps_n = ps * self.cos - pc * self.sin  # [dk!]
            # One Newton step towards |phasor|^-1, from |phasor| ~ 1.
            f = 1.5 - 0.5 * (pc_n * pc_n + ps_n * ps_n)  # [dk!]
            pc_n = pc_n * f
            ps_n = ps_n * f

        return o.reshape(h * dv), [S, pc_n, ps_n]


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
    fp32: bool,
    layers: int,
    config: vollo_compiler.Config,
    head_dim: Optional[int] = None,
) -> dict:
    # One group of heads per core when the heads fill the cores evenly, else
    # leave placement to the compiler.
    cores = config.num_cores
    partitions = cores if num_heads % cores == 0 else None

    input = torch.randn(2, hidden_size)

    model = nn.Sequential().extend(
        YOCOGatedRetention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            fp32=fp32,
            head_partitions=partitions,
        )
        for _ in range(layers)
    )
    meta = dict(fp32=fp32, hidden_size=hidden_size, num_heads=num_heads, layers=layers)
    if head_dim is not None:
        meta["head_dim"] = head_dim

    return dict(
        model=model,
        x=input,
        time_axis=0,
        # Reading the state is a matmul by an activation.
        allow_dynamic_weights=True,
        meta=meta,
    )


SIZES = [
    dict(hidden_size=192, num_heads=6, fp32=False, layers=1),
    dict(hidden_size=192, num_heads=6, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, num_heads=6, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, fp32=True, layers=1),
    dict(hidden_size=512, num_heads=6, head_dim=64, fp32=False, layers=2),
    dict(hidden_size=512, num_heads=6, head_dim=64, fp32=True, layers=2),
    dict(hidden_size=768, num_heads=12, fp32=False, layers=1),
    dict(hidden_size=768, num_heads=12, fp32=True, layers=1),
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
