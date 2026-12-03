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


class HGRN2Attention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: Optional[int] = None,
        expand_ratio: Optional[int] = 128,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        elementwise_affine: Optional[bool] = True,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
        head_dim: Optional[int] = None,
        lower_bound: Optional[torch.Tensor] = None,
    ):
        """
        FLA's HGRN2 layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2404.07904

        Per head, with a state S of shape [head_f_dim, head_i_dim], the forget
        gate doubling as the key (1 - forget), its lower bound lb (0 without
        one), and no output gate:

        ```
        q, f, i = W_q x, W_f x, W_i x
        q       = silu(q) * head_f_dim**-0.5
        a       = lb + (1 - lb) sigmoid(f)       decay, per key lane
        k       = 1 - a
        S       = a S + k i^T
        o       = S^T q
        y       = W_o RMSNorm(cat of every head's o)
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode` and `layer_idx` are not ported.
          - `norm_eps` is not ported, as FLA's forward does not read it.
          - `forward`'s `lower_bound` is a constructor argument, as it is
            constant once trained.

        Args:
            hidden_size:        Dimension of the input and output, and, unless
                                `head_dim` is set, of the values (head_i_dim =
                                hidden_size / num_heads).
            num_heads:          Number of heads; ignored unless `expand_ratio`
                                is None.
            expand_ratio:       head_f_dim, the query/forget-gate head
                                dimension; if not None, num_heads =
                                hidden_size // expand_ratio.
            use_short_conv:     Apply a short convolution (no activation) to
                                each of q, f and i.
            conv_size:          Kernel size of the short convolutions.
            conv_bias:          Whether the short convolutions have a bias.
            elementwise_affine: Whether the output RMSNorm has a weight.
            fp32:               (zoo) Use fp32 hidden state to improve accuracy.
            head_partitions:    (zoo) Split the heads into this many equal
                                groups and run group `p`'s q/f/i and
                                recurrence on core `p`, or None to leave
                                placement to the compiler. Must divide
                                `num_heads`, and not exceed the target
                                config's core count.
            head_dim:           (zoo) head_f_dim and head_i_dim both, making
                                the q/f/i projections, output norm and
                                o_proj's input num_heads * head_dim wide, or
                                None for FLA's heads. Needs `num_heads`, with
                                `expand_ratio=None`.
            lower_bound:        The forget gate's lower bound per key lane,
                                [num_heads * head_f_dim], or None for none.
                                Layer `l` of an FLA HGRN2 model takes row `l`
                                of `lb.cumsum(0) - lb[0]`, with
                                `lb = lower_bounds.softmax(0)` of the model's
                                `lower_bounds`; layer 0's is zero.
        """
        super().__init__()

        if head_dim is not None and (expand_ratio is not None or num_heads is None):
            raise ValueError(
                "head_dim needs num_heads, with expand_ratio=None, got "
                f"num_heads={num_heads}, expand_ratio={expand_ratio}"
            )
        if head_dim is not None and head_dim < 1:
            raise ValueError(f"head_dim ({head_dim}) must be positive")

        # FLA's resolution of the head shape.
        if expand_ratio is not None:
            num_heads = hidden_size // expand_ratio
        elif num_heads is not None:
            expand_ratio = hidden_size // num_heads
        else:
            raise ValueError("One of `expand_ratio` or `num_heads` should be provided.")
        if num_heads < 1 or (head_dim is None and hidden_size % num_heads != 0):
            raise ValueError(
                f"hidden_size ({hidden_size}) must be a multiple of "
                f"num_heads ({num_heads})"
            )
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.head_f_dim = head_dim or expand_ratio  # dk
        self.head_i_dim = head_dim or hidden_size // num_heads  # dv
        self.use_short_conv = use_short_conv
        self.head_partitions = head_partitions

        H, dk, dv = num_heads, self.head_f_dim, self.head_i_dim
        if lower_bound is not None and lower_bound.shape != (H * dk,):
            raise ValueError(
                f"lower_bound must have shape ({H * dk},), got "
                f"{tuple(lower_bound.shape)}"
            )

        # The groups hold FLA's q/f/i modules, split by rows, and their rows of
        # the lower bound.
        P = head_partitions or 1
        bounds = [None] * P if lower_bound is None else lower_bound.chunk(P)
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=H // P,
                head_f_dim=dk,
                head_i_dim=dv,
                use_short_conv=use_short_conv,
                conv_size=conv_size,
                conv_bias=conv_bias,
                fp32=fp32,
                lower_bound=bound,
            )
            for bound in bounds
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        # One full-width norm over every head, after the cat, as FLA's g_norm.
        # FLA hard-wires its eps.
        self.g_norm = nn.RMSNorm(
            H * dv, eps=1e-5, elementwise_affine=bool(elementwise_affine)
        )
        self.o_proj = nn.Linear(H * dv, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        # Each group runs on its own core. The norm spans every head, so it
        # follows the cat.
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                outs.append(group(x))  # [T h*dv!]

        o = torch.cat(outs, dim=-1)  # [T H*dv!]
        # [T H*dv!] -> [T hidden_size!]
        return _gated_rmsnorm_linear(self.g_norm, self.o_proj, o, None)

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
    A group of heads: their q/f/i projections, short convolutions and
    recurrence, which is what one core runs under `head_partitions`. The
    submodules carry FLA's names, and hold the group's rows of FLA's tensors.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_f_dim: int,
        head_i_dim: int,
        use_short_conv: bool,
        conv_size: int,
        conv_bias: bool,
        fp32: bool,
        lower_bound: Optional[torch.Tensor],
    ):
        super().__init__()
        self.num_heads = num_heads  # h
        self.head_f_dim = head_f_dim  # dk
        self.head_i_dim = head_i_dim  # dv
        self.use_short_conv = use_short_conv

        h, dk, dv = num_heads, head_f_dim, head_i_dim

        self.q_proj = nn.Linear(hidden_size, h * dk, bias=False)
        self.f_proj = nn.Linear(hidden_size, h * dk, bias=False)
        self.i_proj = nn.Linear(hidden_size, h * dv, bias=False)
        if use_short_conv:
            self.q_conv1d = _ShortConvolution(
                h * dk, conv_size, conv_bias, activation=None
            )
            self.f_conv1d = _ShortConvolution(
                h * dk, conv_size, conv_bias, activation=None
            )
            self.i_conv1d = _ShortConvolution(
                h * dv, conv_size, conv_bias, activation=None
            )

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_GatedLinearAttentionStep(h, dk, dv, fp32))
        self.S0 = nn.Buffer(torch.zeros(h, dk, dv), persistent=False)
        # The decay spans [lb, 1], so its complement is 1 - lb times
        # sigmoid(-f).
        self.gate_span = (
            None
            if lower_bound is None
            else nn.Buffer(1 - lower_bound.detach(), persistent=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            o: [T, h*dv!]   ready for the norm
        """
        dk = self.head_f_dim

        q = self.q_proj(x)  # [T h*dk!]
        f = self.f_proj(x)  # [T h*dk!]
        i = self.i_proj(x)  # [T h*dv!]
        if self.use_short_conv:
            q = _short_conv(self.q_conv1d, q)
            f = _short_conv(self.f_conv1d, f)
            i = _short_conv(self.i_conv1d, i)

        q = F.silu(q) * dk**-0.5  # [T h*dk!]

        # The decay's complement 1 - a, which the step's fp32 update takes in
        # place of the decay, and the read's query, decayed.
        k = torch.sigmoid(-f)  # [T h*dk!] 1 - a without a lower bound
        if self.gate_span is None:
            qa = q * torch.sigmoid(f)  # [T h*dk!]
        else:
            k = k * self.gate_span  # [T h*dk!]
            qa = q * (1 - k)  # [T h*dk!]

        o: torch.Tensor = self.scan(
            [q, k, i, qa], self.S0, input_axis=[0] * 4, output_axis=0
        )  # [T h*dv!]
        return o


class _GatedLinearAttentionStep(nn.Module):
    """
    One timestep of HGRN2's gated linear attention, for a group of h heads with
    state S: [h, dk!, dv]. The read is from the old state, which keeps the state
    update off the output's critical path:

    ```
    r   = (a*q) @ S                               [h 1 dk!] @ [h dk! dv]
    o   = r + (q . k) v                           == S_new^T q
    S   = S + k (v^T - S)                         (fp32)
    ```

    with the decay `a = 1 - k`, since
    `S_new = diag(a) S + k v^T = S + diag(k) (1 v^T - S)`, and
    `(diag(a) S)^T q = S^T (a*q)`. a*q arrives precomputed.

    The key lanes are the state's data dimension, so k scales S lane by lane and
    only v is transposed for the outer product.
    """

    @beartype
    def __init__(self, n_heads: int, d_key: int, d_value: int, fp32: bool):
        super().__init__()
        self.h, self.dk, self.dv = n_heads, d_key, d_value
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
                  q: [h*dk!]       pre-scaled by dk**-0.5
                  k: [h*dk!]       1 - the decay, on the key lanes
                  v: [h*dv!]
                 qa: [h*dk!]       q times the decay
                  S: [h, dk!, dv]

        Returns:
                  o: [h*dv!]
                  S: [h, dk!, dv]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        qa = inputs[3].view(h, dk)  # [h dk!]

        # [h 1 dk!] @ [h dk! dv] -> [h 1 dv!]
        r = qa.unsqueeze(1) @ S
        o = r[:, 0] + (q * k).sum(-1, keepdim=True) * v  # [h dv!]

        with self.fp_context():
            # The one transpose, v: [h dv!] -> [h 1! dv], by slicing the data
            # dimension apart, so the outer product is a broadcast multiply.
            # Inside the fp32 region, so that v is converted once, not per slice.
            vT = torch.stack([v[:, i : i + 1] for i in range(dv)], dim=-1)
            # [h dk! dv] + [h dk! 1] * ([h 1! dv] - [h dk! dv]) -> [h dk! dv]
            S = S + k.unsqueeze(-1) * (vT - S)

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

    # FLA's initial lower bounds: layer i of L takes i / L, so layer 0 none.
    width = num_heads * (head_dim or hidden_size // num_heads)
    model = nn.Sequential().extend(
        HGRN2Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            expand_ratio=None,
            fp32=fp32,
            head_partitions=partitions,
            head_dim=head_dim,
            lower_bound=torch.full((width,), i / layers) if i else None,
        )
        for i in range(layers)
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
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=True, layers=1),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=False, layers=2),
    dict(hidden_size=640, num_heads=6, head_dim=64, fp32=True, layers=2),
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
