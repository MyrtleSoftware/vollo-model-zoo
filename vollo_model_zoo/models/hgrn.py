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


class HGRNAttention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        expand_ratio: int = 1,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        *,
        fp32: bool = True,
        lower_bound: Optional[torch.Tensor] = None,
    ):
        """
        FLA's HGRN layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2311.04823

        Per lane, with a state h of shape [input_dim] (no heads), and the
        forget gate's lower bound lb (0 without one):

        ```
        i, f = W_i x, W_f x
        a    = lb + (1 - lb) sigmoid(f)              the forget gate
        i    = silu(i) * (1 - a)
        h    = a h + i
        o    = RMSNorm(h) * silu(W_g x)
        y    = W_o o
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` and `layer_idx` are not ported.
          - `forward`'s `lower_bound` is a constructor argument, as it is
            constant once trained.
          - `expand_ratio` and `elementwise_affine` are not optional.

        Args:
            hidden_size:        Dimension of the input and output.
            expand_ratio:       input_dim = hidden_size * expand_ratio, the
                                width of the recurrence.
            use_short_conv:     Pass the input and forget-gate projections
                                through short convolutions (no activation).
            conv_size:          Kernel size of the short convolutions.
            conv_bias:          Whether the short convolutions have a bias.
            elementwise_affine: Whether the output RMSNorm has a weight.
            norm_eps:           Epsilon of the output RMSNorm.
            fp32:               (zoo) Use fp32 hidden state to improve accuracy.
            lower_bound:        The forget gate's lower bound per lane,
                                [input_dim], or None for none. Layer `l` of an
                                FLA HGRN model takes row `l` of
                                `lb.cumsum(0) - lb[0]`, with
                                `lb = lower_bounds.softmax(0)` of the model's
                                `lower_bounds`; layer 0's is zero.
        """
        super().__init__()

        self.input_dim = hidden_size * expand_ratio  # D
        self.use_short_conv = use_short_conv

        D = self.input_dim
        if lower_bound is not None and lower_bound.shape != (D,):
            raise ValueError(
                f"lower_bound must have shape ({D},), got {tuple(lower_bound.shape)}"
            )

        self.i_proj = nn.Linear(hidden_size, D, bias=False)
        self.f_proj = nn.Linear(hidden_size, D, bias=False)
        self.g_proj = nn.Linear(hidden_size, D, bias=False)

        if use_short_conv:
            self.f_conv1d = _ShortConvolution(D, conv_size, conv_bias, activation=None)
            self.i_conv1d = _ShortConvolution(D, conv_size, conv_bias, activation=None)

        # One full-width norm, as FLA's FusedRMSNormGated(input_dim), applied
        # with the gate and o_proj by _gated_rmsnorm_linear.
        self.g_norm = nn.RMSNorm(D, eps=norm_eps, elementwise_affine=elementwise_affine)
        self.o_proj = nn.Linear(D, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.h0 = nn.Buffer(torch.zeros(D), persistent=False)
        # The forget gate spans [lb, 1], so its complement is 1 - lb times
        # sigmoid(-f).
        self.gate_span = (
            None
            if lower_bound is None
            else nn.Buffer(1 - lower_bound.detach(), persistent=False)
        )

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_HGRNStep(fp32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        i = self.i_proj(x)  # [T D!]
        f = self.f_proj(x)  # [T D!]
        if self.use_short_conv:
            i = _short_conv(self.i_conv1d, i)  # [T D!]
            f = _short_conv(self.f_conv1d, f)  # [T D!]

        # The input gate 1 - a, which is sigmoid(-f) without a lower bound.
        s = torch.sigmoid(-f)  # [T D!]
        if self.gate_span is not None:
            s = s * self.gate_span  # [T D!]
        u = F.silu(i)  # [T D!]

        o: torch.Tensor = self.scan(
            [u, s],
            self.h0,  # [D!]
            input_axis=[0] * 2,
            output_axis=0,
        )  # [T D!]

        gate = F.silu(self.g_proj(x))  # [T D!]
        return _gated_rmsnorm_linear(self.g_norm, self.o_proj, o, gate)


class _HGRNStep(nn.Module):
    """
    One timestep of HGRN's gated linear recurrence, lane by lane, with state h:
    [D!]. The output is the new state:

    ```
    h   = h + s * (u - h)                         (fp32)
    o   = h
    ```

    That is `a h + (1 - a) u` with `s = 1 - a`, as three ops and no exp.
    """

    @beartype
    def __init__(self, fp32: bool):
        super().__init__()
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], h: torch.Tensor):
        """
        Inputs:
                  u: [D!]   input, silu(i)
                  s: [D!]   input gate, 1 - a
                  h: [D!]

        Returns:
                  o: [D!]
                  h: [D!]
        """
        with self.fp_context():
            h = h + inputs[1] * (inputs[0] - h)  # [D!]

        return h, h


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
    hidden_size: int, fp32: bool, layers: int, config: vollo_compiler.Config
) -> dict:
    input = torch.randn(2, hidden_size)

    # No partitioning: there are no heads.
    # FLA's initial lower bounds: layer i of L takes i / L, so layer 0 none.
    model = nn.Sequential().extend(
        HGRNAttention(
            hidden_size=hidden_size,
            fp32=fp32,
            lower_bound=torch.full((hidden_size,), i / layers) if i else None,
        )
        for i in range(layers)
    )

    return dict(
        model=model,
        x=input,
        time_axis=0,
        meta=dict(
            fp32=fp32,
            hidden_size=hidden_size,
            layers=layers,
        ),
    )


SIZES = [
    dict(hidden_size=256, fp32=False, layers=1),
    dict(hidden_size=256, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, fp32=False, layers=1),
    dict(hidden_size=512, fp32=True, layers=1),
    dict(hidden_size=512, fp32=False, layers=2),
    dict(hidden_size=512, fp32=True, layers=2),
    dict(hidden_size=1024, fp32=False, layers=1),
    dict(hidden_size=1024, fp32=True, layers=1),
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
