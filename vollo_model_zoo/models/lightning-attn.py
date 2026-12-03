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


class MiniMaxLightningAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 4096,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        head_dim: Optional[int] = None,
        hidden_act: Literal["silu"] = "silu",
        layer_idx: int = 0,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        MiniMax-01's Lightning Attention layer, as ported to transformers (FLA
        has only the op), see:

            - https://github.com/huggingface/transformers
            - https://arxiv.org/abs/2501.08313

        Per head h, with a state S of shape [head_dim, head_dim]:

        ```
        q, k, v = silu(W_qkv x)                      one projection
        slope   = 2**(-8 (h + 1) / H) * (1 - l / (L - 1 + 1e-5) + 1e-5)
        S       = exp(-slope) S + k v^T
        o       = S^T q
        y       = W_out (RMSNorm(o) * sigmoid(W_gate x))
        ```

        where l = layer_idx and L = num_hidden_layers, and the RMSNorm spans
        every head.

        A trained transformers layer loads directly:

        ```python
        model.load_state_dict(hf_layer.state_dict(), strict=True)
        ```

        Differences from transformers:

          - The four decay buffers (`slope_rate`, `query_decay`, `key_decay`,
            `diagonal_decay`) are not in the state dict: a load hook checks
            `slope_rate` against the layer's own and drops them.
          - `block_size` is not ported, and the forward takes only the hidden
            states.
          - `hidden_act` is limited to "silu".
          - The MiniMaxConfig fields the layer does not read are not
            arguments.

        Args:
            hidden_size:            Dimension of the input and output.
            num_hidden_layers:      Number of layers in the model; with
                                    `layer_idx`, it sets the decays.
            num_attention_heads:    Number of heads.
            head_dim:               Dimension of each head's query, key and
                                    value (default: hidden_size //
                                    num_attention_heads).
            hidden_act:             Activation of the q/k/v projection.
            layer_idx:              Index of this layer in the model, from 0:
                                    deeper layers decay more slowly. (A
                                    transformers argument with no default; 0
                                    here.)
            fp32:                   (zoo) Use fp32 hidden state to improve
                                    accuracy.
            head_partitions:        (zoo) Split the heads into this many equal
                                    groups and run group `p`'s recurrence on
                                    core `p`, or None to leave placement to the
                                    compiler. Must divide `num_attention_heads`,
                                    and not exceed the target config's core
                                    count.
        """
        super().__init__()

        head_dim = head_dim or hidden_size // num_attention_heads
        if not 0 <= layer_idx < num_hidden_layers:
            raise ValueError(
                f"layer_idx ({layer_idx}) must index one of the "
                f"num_hidden_layers ({num_hidden_layers})"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_attention_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of the number of heads ({num_attention_heads})"
            )

        self.num_heads = num_attention_heads  # H
        self.head_dim = head_dim  # d
        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        self.head_partitions = head_partitions

        H, d = num_attention_heads, head_dim

        self.qkv_proj = nn.Linear(hidden_size, H * 3 * d, bias=False)
        self.output_gate = nn.Linear(hidden_size, H * d, bias=False)
        # transformers' MiniMaxRMSNorm(H * d), with its default eps.
        self.norm = nn.RMSNorm(H * d, eps=1e-6)
        self.out_proj = nn.Linear(H * d, hidden_size, bias=False)

        # The layer's decay per head, computed as transformers does.
        self.slope_rate = self._slope_rate()  # [H 1 1]
        decay = torch.exp(-self.slope_rate[:, 0, 0])  # [H]
        self.register_load_state_dict_pre_hook(self._load_hf_keys)

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_LightningAttentionStep(heads, d, d, fp32))
            for heads in decay.chunk(head_partitions or 1)
        )
        self.S0 = nn.Buffer(torch.zeros(H, d, d), persistent=False)

    def _slope_rate(self) -> torch.Tensor:
        """
        transformers' `get_slope_rate`, verbatim: [H, 1, 1].
        """
        base = 1 / (2 ** (8 / self.num_heads))
        exponent = torch.arange(self.num_heads) + 1
        factor = 1 - self.layer_idx / (self.num_hidden_layers - 1 + 1e-5) + 1e-5

        rate = base**exponent
        rate = rate * factor
        return rate[:, None, None]

    def _load_hf_keys(self, _module, state_dict, prefix, *_hook_args):
        slope_rate = state_dict.pop(prefix + "slope_rate", None)
        # The shape is checked first: another head count may leave every
        # parameter's shape unchanged. 5e-3 passes a bf16 checkpoint, and
        # fails the neighbouring layer of an 80-layer model (1.3% apart).
        if slope_rate is not None and (
            slope_rate.shape != self.slope_rate.shape
            or not torch.allclose(
                slope_rate.float().cpu(), self.slope_rate, rtol=5e-3, atol=0
            )
        ):
            raise ValueError(
                f"the checkpoint's slope_rate is not this layer's "
                f"(num_attention_heads {self.num_heads}, layer_idx "
                f"{self.layer_idx} of num_hidden_layers {self.num_hidden_layers})"
            )
        for name in ("query_decay", "key_decay", "diagonal_decay"):
            state_dict.pop(prefix + name, None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        H, d = self.num_heads, self.head_dim
        h = H // len(self.scans)  # heads per group

        qkv = F.silu(self.qkv_proj(x))  # [T H*3*d!]
        q = _deinterleave(qkv, H, d, 0)  # [T H*d!]
        k = _deinterleave(qkv, H, d, 1)  # [T H*d!]
        v = _deinterleave(qkv, H, d, 2)  # [T H*d!]

        # Each group slices its heads from the wide activations; only its
        # recurrence is pinned to its core, as the norm spans every head.
        outs = []
        for p, scan in enumerate(self.scans):
            f = slice(p * h * d, (p + 1) * h * d)
            with self._on_core(p):
                o: torch.Tensor = scan(
                    [q[:, f], k[:, f], v[:, f]],
                    self.S0[p * h : (p + 1) * h],  # [h d! d]
                    input_axis=[0] * 3,
                    output_axis=0,
                )  # [T h*d!]
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T H*d!]
        gate = torch.sigmoid(self.output_gate(x))  # [T H*d!]
        return _gated_rmsnorm_linear(
            self.norm, self.out_proj, o, gate
        )  # [T hidden_size!]

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _LightningAttentionStep(nn.Module):
    """
    One timestep of lightning attention, for a group of h heads with state S:
    [h, dk!, dv]. The read is from the old state, which keeps the state update
    off the output's critical path:

    ```
    a   = exp(-slope)                             a constant per head
    r   = (a*q) @ S                               [h 1 dk!] @ [h dk! dv]
    w   = v                                       no delta rule
    o   = r + (q . k) w                           == S_new^T q
    S   = a * S + k w^T                           (fp32)
    ```

    since `S_new = a S + k w^T`, and `(a S)^T q = S^T (a*q)`.
    """

    @beartype
    def __init__(self, decay: torch.Tensor, d_key: int, d_value: int, fp32: bool):
        super().__init__()
        self.h, self.dk, self.dv = len(decay), d_key, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

        # Each constant is stored in the shape it is used in, as a buffer may
        # not be reshaped in forward.
        a = decay[:, None].repeat(1, d_key)  # [h dk]
        self.a = nn.Buffer(a, persistent=False)  # [h dk]
        self.a_col = nn.Buffer(a[:, :, None], persistent=False)  # [h dk 1]

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
               q, k: [h*dk!]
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
        r = (q * self.a).unsqueeze(1) @ S
        w = v  # [h dv!]
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * w  # [h dv!]

        with self.fp_context():
            # The one transpose, w: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that w is converted once, not per slice.
            wT = torch.stack([w[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! 1] * [h dk! dv] + [h dk! 1] * [h 1! dv] -> [h dk! dv]
            S = self.a_col * S + k.unsqueeze(-1) * wT

        return o.reshape(h * dv), S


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


def _deinterleave(qkv: torch.Tensor, heads: int, dim: int, i: int) -> torch.Tensor:
    """
    [T, heads*3*dim!] -> [T, heads*dim!]: the `i`th of q, k, v from a fused
    projection laid out [q k v] per head, as transformers splits it.
    """
    return torch.cat(
        [qkv[:, (3 * n + i) * dim : (3 * n + i + 1) * dim] for n in range(heads)],
        dim=-1,
    )


@beartype
def instance(
    hidden_size: int,
    num_attention_heads: int,
    head_dim: int,
    fp32: bool,
    layers: int,
    config: vollo_compiler.Config,
) -> dict:
    # One group of heads per core when the heads fill the cores evenly, else
    # leave placement to the compiler.
    cores = config.num_cores
    partitions = cores if num_attention_heads % cores == 0 else None

    input = torch.randn(2, hidden_size)

    model = nn.Sequential().extend(
        MiniMaxLightningAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            head_dim=head_dim,
            fp32=fp32,
            head_partitions=partitions,
            layer_idx=i,
        )
        for i in range(layers)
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
            num_attention_heads=num_attention_heads,
            head_dim=head_dim,
            layers=layers,
        ),
    )


SIZES = [
    dict(hidden_size=256, num_attention_heads=6, head_dim=32, fp32=False, layers=1),
    dict(hidden_size=256, num_attention_heads=6, head_dim=32, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, num_attention_heads=6, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=512, num_attention_heads=6, head_dim=64, fp32=True, layers=1),
    dict(hidden_size=512, num_attention_heads=6, head_dim=64, fp32=False, layers=2),
    dict(hidden_size=512, num_attention_heads=6, head_dim=64, fp32=True, layers=2),
    dict(hidden_size=1024, num_attention_heads=12, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=1024, num_attention_heads=12, head_dim=64, fp32=True, layers=1),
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
