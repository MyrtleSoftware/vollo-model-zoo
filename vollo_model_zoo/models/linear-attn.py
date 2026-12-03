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


class LinearAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_k: int | float = 1.0,
        expand_v: int | float = 1.0,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        feature_map: Literal[
            "elementwise_product", "t2r", "elu", "relu", "identity"
        ] = "elementwise_product",
        tie_feature_map_qk: bool = False,
        output_norm: Literal["rmsnorm", "identity"] = "rmsnorm",
        norm_q: bool = False,
        norm_k: bool = False,
        do_feature_map_norm: Literal[False] = False,
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's linear attention layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2006.16236

        Per head, with a state S of shape [head_k_dim, head_v_dim]:

        ```
        q, k, v = phi_q(W_q x), phi_k(W_k x), W_v x
        q       = q * head_k_dim**-0.5
        S       = S + k v^T
        o       = RMSNorm(S^T q)
        y       = W_o o
        ```

        where phi is FLA's feature map: by default ("elementwise_product") the
        Hadamard product of two learned Linear(head_k_dim, head_k_dim) maps,
        shared by every head.

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` and `layer_idx` are not ported.
          - `feature_map` omits "hedgehog" and "dpfp".
          - `do_feature_map_norm` must be False.

        Args:
            hidden_size:        Dimension of the input and output.
            expand_k:           Total key dimension = hidden_size * expand_k,
                                split over the heads.
            expand_v:           Total value dimension = hidden_size * expand_v,
                                split over the heads.
            num_heads:          Number of query (and value) heads.
            num_kv_heads:       Number of key/value heads, a divisor of
                                `num_heads`. Fewer is Grouped Query Attention:
                                query head `i` reads key/value head `i //
                                (num_heads // num_kv_heads)`.
            feature_map:        The map phi applied to each query and key head:
                                "elementwise_product" (layer1(x) * layer2(x)),
                                "t2r" (relu(layer(x))), "elu" (elu(x) + 1),
                                "relu" or "identity".
            tie_feature_map_qk: Share one feature map between queries and keys.
            output_norm:        "rmsnorm" (per head, weight shared over heads)
                                or "identity".
            norm_q:             Divide each query head by its sum (+ 1e-4).
            norm_k:             Divide each key head by its sum (+ 1e-4).
            do_feature_map_norm: Not ported; must be False.
            elementwise_affine: Whether the output RMSNorm has a weight.
            norm_eps:           Epsilon of the per-head output RMSNorm.
            fp32:               (zoo) Use fp32 hidden state to improve accuracy.
            head_partitions:    (zoo) Split the heads into this many equal
                                groups and run group `p`'s feature maps,
                                recurrence and norm on core `p`, or None
                                to leave placement to the compiler. Must divide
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
        self.norm_q = norm_q
        self.norm_k = norm_k
        self.output_norm = output_norm
        self.head_partitions = head_partitions

        H, KVH, dk, dv = num_heads, num_kv_heads, self.head_k_dim, self.head_v_dim

        self.feature_map_q = _FeatureMap(feature_map, dk)
        if tie_feature_map_qk:
            self.feature_map_k = self.feature_map_q
        else:
            self.feature_map_k = _FeatureMap(feature_map, dk)

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, KVH * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, KVH * dv, bias=False)

        if output_norm == "rmsnorm":
            # One weight shared by every head, as FLA's RMSNorm(dv). q goes
            # unscaled: RMSNorm(c * y) == RMSNorm(y) with eps / c**2 for eps,
            # so dk**-0.5 moves into eps.
            self.norm = nn.RMSNorm(
                dv, eps=norm_eps * dk, elementwise_affine=elementwise_affine
            )
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_LinearAttentionStep(H // P, dk, dv, fp32))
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
        h = H // len(self.scans)  # heads per group

        q = self.q_proj(x)  # [T H*dk!]
        k = _repeat_heads(self.k_proj(x), KVH, dk, H // KVH)  # [T H*dk!]
        v = _repeat_heads(self.v_proj(x), KVH, dv, H // KVH)  # [T H*dv!]

        # Each group of heads is sliced out of the wide activations, and its
        # feature maps, recurrence and norm run on its own core.
        outs = []
        for p, scan in enumerate(self.scans):
            fk = slice(p * h * dk, (p + 1) * h * dk)
            fv = slice(p * h * dv, (p + 1) * h * dv)
            with self._on_core(p):
                phi_q = _feature_map(self.feature_map_q, q[:, fk], h, dk, self.norm_q)
                phi_k = _feature_map(self.feature_map_k, k[:, fk], h, dk, self.norm_k)
                if self.output_norm == "identity":
                    phi_q = phi_q * dk**-0.5  # [T h*dk!]
                o: torch.Tensor = scan(
                    [phi_q, phi_k, v[:, fv]],
                    self.S0[p * h : (p + 1) * h],  # [h dk! dv]
                    input_axis=[0] * 3,
                    output_axis=0,
                )  # [T h*dv!]
                if self.output_norm == "rmsnorm":
                    o = self.norm(o.reshape(-1, h, dv))  # [T h dv!]
                    o = o.reshape(-1, h * dv)  # [T h*dv!]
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


class _LinearAttentionStep(nn.Module):
    """
    One timestep of linear attention, for a group of h heads with state S:
    [h, dk!, dv]. The read is from the old state, which keeps the state update
    off the output's critical path:

    ```
    r   = q @ S                                   [h 1 dk!] @ [h dk! dv]
    w   = v                                       no delta rule
    o   = r + (q . k) w                           == S_new^T q
    S   = S + k w^T                               (fp32)
    ```

    since `S_new = S + k w^T`.
    """

    @beartype
    def __init__(self, n_heads: int, d_key: int, d_value: int, fp32: bool):
        super().__init__()
        self.h, self.dk, self.dv = n_heads, d_key, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
               q, k: [h*dk!]       feature-mapped; q pre-scaled by dk**-0.5
                                 unless the output is normalised
                  v: [h*dv!]
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]

        # [h 1 dk!] @ [h dk! dv] -> [h 1 dv!]
        r = q.unsqueeze(1) @ S
        w = v  # [h dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * w  # [h dv!]

        with self.fp_context():
            # The one transpose, w: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! dv] + [h dk! 1] * [h 1! dv] -> [h dk! dv]
            S = S + k.unsqueeze(-1) * wT

        return o.reshape(h * dv), S


class _FeatureMap(nn.Module):
    """
    FLA's per-head feature maps, with FLA's submodule names: HadamardFeatureMap's
    `layer1` / `layer2` ("elementwise_product") and T2RFeatureMap's `layer`
    ("t2r"). Each Linear contracts the data dimension, so one weight serves
    every head, as in FLA.
    """

    @beartype
    def __init__(
        self,
        kind: Literal["elementwise_product", "t2r", "elu", "relu", "identity"],
        head_dim: int,
    ):
        super().__init__()
        self.kind = kind
        if kind == "elementwise_product":
            self.layer1 = nn.Linear(head_dim, head_dim)
            self.layer2 = nn.Linear(head_dim, head_dim)
        elif kind == "t2r":
            self.layer = nn.Linear(head_dim, head_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [T, heads, dim!] -> [T, heads, dim!]
        """
        if self.kind == "elementwise_product":
            return self.layer1(x) * self.layer2(x)
        if self.kind == "t2r":
            return F.relu(self.layer(x))
        if self.kind == "elu":
            # FLA's elu_p1. F.elu is unsupported.
            return torch.where(x >= 0, x + 1, x.clamp(max=0).exp())
        if self.kind == "relu":
            return F.relu(x)
        return x


def _feature_map(
    fmap: _FeatureMap, x: torch.Tensor, heads: int, dim: int, normalise: bool
) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*dim!]: FLA's per-head feature map `fmap`,
    then, if `normalise` (FLA's norm_q / norm_k), x / (sum(x) + 1e-4) per head.
    """
    x = fmap(x.reshape(-1, heads, dim))  # [T heads dim!]
    if normalise:
        x = x / (x.sum(-1, keepdim=True) + 1e-4)  # [T heads 1!] broadcast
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
        LinearAttention(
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
        hidden_size=320,
        expand_k=192 / 320,
        expand_v=192 / 320,
        num_heads=6,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=320,
        expand_k=192 / 320,
        expand_v=192 / 320,
        num_heads=6,
        fp32=True,
        layers=1,
    ),
    # ~1M parameters baseline
    dict(
        hidden_size=640,
        expand_k=384 / 640,
        expand_v=384 / 640,
        num_heads=6,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=640,
        expand_k=384 / 640,
        expand_v=384 / 640,
        num_heads=6,
        fp32=True,
        layers=1,
    ),
    dict(
        hidden_size=640,
        expand_k=384 / 640,
        expand_v=384 / 640,
        num_heads=6,
        fp32=False,
        layers=2,
    ),
    dict(
        hidden_size=640,
        expand_k=384 / 640,
        expand_v=384 / 640,
        num_heads=6,
        fp32=True,
        layers=2,
    ),
    dict(
        hidden_size=1280,
        expand_k=768 / 1280,
        expand_v=768 / 1280,
        num_heads=12,
        fp32=False,
        layers=1,
    ),
    dict(
        hidden_size=1280,
        expand_k=768 / 1280,
        expand_v=768 / 1280,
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
