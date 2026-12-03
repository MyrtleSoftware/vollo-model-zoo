# /// script
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

from contextlib import nullcontext
from typing import Literal, Optional

import torch
import vollo_compiler
import vollo_torch
from beartype import beartype
from tabulate import tabulate
from torch import nn


class BasedLinearAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int,
        feature_dim: int = 16,
        num_key_value_heads: int = 12,
        num_heads: int = 12,
        feature_name: Literal["taylor_exp"] = "taylor_exp",
        causal: Literal[True] = True,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's Based layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2402.18668

        Per head, with states S of shape [F, head_v_dim] and z of shape [F],
        where F = 1 + feature_dim + feature_dim * (feature_dim + 1) / 2:

        ```
        q, k, v = phi(W_q x), phi(W_k x), W_v x       Taylor feature map phi
        S       = S + k v^T
        z       = z + k
        o       = S^T q / (z . q + 1e-6)
        y       = W_o o
        ```

        where `phi(x) = [1, x', x'_i^2 / sqrt(2), x'_i x'_j (i < j)]` of
        `x' = x / feature_dim**0.25` is FLA's TaylorFeatureMap, so that
        `phi(q) . phi(k) = 1 + s + s^2 / 2` with
        `s = q . k / sqrt(feature_dim)`: the second-order Taylor expansion of
        exp(s), the softmax attention weight that Based approximates.

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` is not ported: this computes FLA's default, "parallel".
          - `causal` must be True.
          - `eps` is not ported: FLA reads it only on its non-causal path.

        Args:
            hidden_size:         Dimension of the input and output.
            feature_dim:         Dimension of each query/key head before the
                                 feature map, which widens it to F.
            num_key_value_heads: Number of key/value heads; FLA requires it
                                 to equal `num_heads`.
            num_heads:           Number of heads. head_v_dim = hidden_size //
                                 num_heads.
            feature_name:        The feature map; only "taylor_exp", as FLA.
            causal:              Must be True.
            fp32:                (zoo) Use fp32 hidden state to improve
                                 accuracy.
            head_partitions:     (zoo) Split the heads into this many equal
                                 groups and run group `p`'s feature maps,
                                 recurrences and normalisers on core `p`,
                                 or None to leave placement to the
                                 compiler. Must divide `num_heads`, and not
                                 exceed the target config's core count.
        """
        super().__init__()

        # FLA's checks.
        if num_key_value_heads != num_heads:
            raise ValueError(
                f"num_key_value_heads ({num_key_value_heads}) must equal "
                f"num_heads ({num_heads})"
            )
        if feature_dim < 1 or num_heads < 1 or hidden_size < num_heads:
            raise ValueError(
                f"feature_dim ({feature_dim}) and num_heads ({num_heads}) must be "
                f"positive, and hidden_size ({hidden_size}) at least num_heads"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_k_dim = feature_dim  # d
        self.head_v_dim = hidden_size // num_heads  # dv
        self.feature_size = _taylor_size(feature_dim)  # F
        self.head_partitions = head_partitions

        H, d, dv, F = num_heads, feature_dim, self.head_v_dim, self.feature_size

        self.q_proj = nn.Linear(hidden_size, H * d, bias=False)
        self.k_proj = nn.Linear(hidden_size, H * d, bias=False)
        self.v_proj = nn.Linear(hidden_size, H * dv, bias=False)
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.S0 = nn.Buffer(torch.zeros(H, F, dv), persistent=False)
        self.z0 = nn.Buffer(torch.zeros(H, F), persistent=False)

        # The Taylor feature map of one head, as the product of two constant
        # affine maps (see _taylor_factors).
        A, a, B, b = _taylor_factors(d)
        self.phi_A = nn.Buffer(A, persistent=False)  # [F, d]
        self.phi_a = nn.Buffer(a, persistent=False)  # [F]
        self.phi_B = nn.Buffer(B, persistent=False)  # [F, d]
        self.phi_b = nn.Buffer(b, persistent=False)  # [F]

        # One Scan per head. The steps own no parameters, so this adds no
        # state-dict keys.
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_NormalizedLinearAttentionStep(F, dv, fp32))
            for _ in range(H)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        d, dv = self.head_k_dim, self.head_v_dim
        h = self.num_heads // (self.head_partitions or 1)  # heads per partition

        q = self.q_proj(x)  # [T H*d!]
        k = self.k_proj(x)  # [T H*d!]
        v = self.v_proj(x)  # [T H*dv!]

        # Each head is sliced from the wide activations; only its feature maps,
        # recurrence and normaliser are pinned to its group's core.
        outs = []
        for i, scan in enumerate(self.scans):
            with self._on_core(i // h):
                o: torch.Tensor = scan(
                    [
                        self._phi(q[:, i * d : (i + 1) * d]),  # [T F!]
                        self._phi(k[:, i * d : (i + 1) * d]),  # [T F!]
                        v[:, i * dv : (i + 1) * dv],  # [T dv!]
                    ],
                    [
                        self.S0[i],  # [F! dv]
                        self.z0[i],  # [F!]
                    ],
                    input_axis=[0] * 3,
                    output_axis=0,
                )  # [T dv!]
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T H*dv!]
        return self.o_proj(o)  # [T hidden_size!]

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        """
        [T, d!] -> [T, F!]: FLA's TaylorFeatureMap of one head.
        """
        a = nn.functional.linear(x, self.phi_A, self.phi_a)  # [T F!]
        b = nn.functional.linear(x, self.phi_B, self.phi_b)  # [T F!]
        return a * b

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _NormalizedLinearAttentionStep(nn.Module):
    """
    One timestep of normalised linear attention, for one head with states S:
    [dk!, dv] and z: [dk!]. The reads are from the old states, which keeps the
    state updates off the output's critical path:

    ```
    r   = q @ S                                   [1 dk!] @ [dk! dv]
    w   = v                                       no delta rule
    o   = r + (q . k) w                           == S_new^T q
    n   = q . z + q . k                           == z_new . q
    o   = o / (n + 1e-6)
    S   = S + k w^T                               (fp32)
    z   = z + k                                   (fp32)
    ```

    since `S_new = S + k w^T` and `z_new = z + k`.
    """

    @beartype
    def __init__(self, d_key: int, d_value: int, fp32: bool):
        super().__init__()
        self.dk, self.dv = d_key, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], states: list[torch.Tensor]):
        """
        Inputs:
               q, k: [dk!]      feature-mapped
                  v: [dv!]
             states: [S, z]
                  S: [dk!, dv]
                  z: [dk!]

        Returns:
                  o: [dv!]
             states: [S, z]
        """
        q, k, v = inputs[0], inputs[1], inputs[2]
        S, z = states[0], states[1]

        r = q.unsqueeze(0) @ S  # [1 dk!] @ [dk! dv] -> [1 dv!]
        w = v  # [dv!]
        qk = (q * k).sum(-1, keepdim=True)  # [1!]
        o = r[0] + qk * w  # [dv!]
        n = (q * z).sum(-1, keepdim=True) + qk  # [1!]
        o = o / (n + 1e-6)  # [dv!]

        with self.fp_context():
            # The one transpose, w: [dv!] -> [1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[i : i + 1] for i in range(self.dv)], dim=-1)
            # [dk! dv] + [dk! 1] * [1! dv] -> [dk! dv]
            S = S + k.unsqueeze(-1) * wT
            z = z + k  # [dk!]

        return o, [S, z]


def _taylor_size(dim: int) -> int:
    """
    The width of the Taylor feature map of a `dim`-wide head.
    """
    return 1 + dim + dim * (dim + 1) // 2


def _taylor_factors(dim: int) -> tuple[torch.Tensor, ...]:
    """
    A, a, B, b such that phi(x) = (A x + a) * (B x + b) is FLA's
    TaylorFeatureMap of one head x: [dim!], in FLA's order
    [1, x', x'_i^2 / sqrt(2), x'_i x'_j (i < j)] of x' = x / dim**0.25, with
    the pairs (i, j) in row-major order. Each lane of A x + a and of
    B x + b is a scaled lane of x, or 1, so the whole map is two Linears and
    one product, with no lane slicing or concatenation.
    """
    F = _taylor_size(dim)
    c = dim**-0.25
    A, a = torch.zeros(F, dim), torch.zeros(F)
    B, b = torch.zeros(F, dim), torch.zeros(F)
    a[0] = b[0] = 1  # 1 = 1 * 1
    for i in range(dim):  # x'_i = x'_i * 1
        A[1 + i, i], b[1 + i] = c, 1
    for i in range(dim):  # x'_i^2 / sqrt(2) = x'_i * (x'_i / sqrt(2))
        A[1 + dim + i, i], B[1 + dim + i, i] = c, c * 2**-0.5
    row = 1 + 2 * dim
    for i in range(dim):
        for j in range(i + 1, dim):
            A[row, i], B[row, j] = c, c
            row += 1
    return A, a, B, b


@beartype
def instance(
    hidden_size: int,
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
        BasedLinearAttention(
            hidden_size=hidden_size,
            num_key_value_heads=num_heads,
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
        # The fp32 sizes otherwise take several times as long to compile, for
        # the same cycle counts.
        quick_compile=True,
        meta=dict(
            fp32=fp32,
            hidden_size=hidden_size,
            num_heads=num_heads,
            layers=layers,
        ),
    )


SIZES = [
    # Heads of dv = D / H = 32 lanes and FLA's feature_dim of 16.
    dict(hidden_size=384, num_heads=12, fp32=False, layers=1),
    dict(hidden_size=384, num_heads=12, fp32=True, layers=1),
    # Two of the small size, as two of the baseline's fp32 states overflow a
    # V80 core's tensor RAM.
    dict(hidden_size=384, num_heads=12, fp32=False, layers=2),
    dict(hidden_size=384, num_heads=12, fp32=True, layers=2),
    # ~1M parameters baseline
    dict(hidden_size=576, num_heads=18, fp32=False, layers=1),
    dict(hidden_size=576, num_heads=18, fp32=True, layers=1),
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
