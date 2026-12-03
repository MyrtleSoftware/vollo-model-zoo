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


class Mamba(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 2048,
        state_size: int = 16,
        conv_kernel: int = 4,
        use_conv_bias: bool = True,
        intermediate_size: int = 2048,
        dt_rank: int | Literal["auto"] = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: Literal["random", "constant"] = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        use_bias: bool = False,
        hidden_act: Literal["silu", "relu"] = "silu",
        *,
        fp32: bool = True,
    ):
        """
        FLA's Mamba layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2312.00752

        Per lane of the inner width, with a state S of shape [state_size]:

        ```
        x, z    = W_in x
        x       = silu(conv(x))
        dt, B, C = W_x x                         (dt_rank, state_size, state_size)
        dt      = softplus(W_dt dt + b_dt)
        a       = exp(dt * -exp(A_log))          per lane and state
        S       = a * S + B * (dt x)
        y       = S . C + D x
        o       = W_out (y * silu(z))
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `layer_idx` and `backend` are not ported.
          - `hidden_act` is limited to "silu" and "relu".

        Args:
            hidden_size:       Dimension of the input and output.
            state_size:        Dimension of each lane's state.
            conv_kernel:       Kernel size of the short convolution.
            use_conv_bias:     Whether the short convolution has a bias.
            intermediate_size: Inner width: the lanes, each with its own state.
            dt_rank:           Rank of the time step's projection, or "auto"
                               for ceil(hidden_size / 16).
            dt_min:            Initial time steps are log-uniform in
                               [dt_min, dt_max].
            dt_max:            See dt_min.
            dt_init:           Initialisation of dt_proj's weight: "random"
                               (uniform) or "constant".
            dt_scale:          Scales dt_proj's initial weight.
            dt_init_floor:     Lower bound on the initial time steps.
            use_bias:          Whether in_proj and out_proj have biases.
            hidden_act:        Activation after the convolution and on the
                               gate: "silu" or "relu".
            fp32:              (zoo) Use fp32 hidden state and decay to improve
                               accuracy.
        """
        super().__init__()

        dt_rank = math.ceil(hidden_size / 16) if dt_rank == "auto" else dt_rank

        self.intermediate_size = intermediate_size  # d
        self.ssm_state_size = state_size  # n
        self.dt_rank = dt_rank  # r
        self.hidden_act = hidden_act

        d, n = intermediate_size, state_size

        self.in_proj = _SplitLinear(hidden_size, [d, d], bias=use_bias)
        self.conv1d = _ShortConvolution(d, conv_kernel, use_conv_bias, None)
        self.x_proj = _SplitLinear(d, [dt_rank, n, n], bias=False)
        self.dt_proj = nn.Linear(dt_rank, d, bias=True)

        # FLA's initialisation
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        else:
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

        # FLA's A_log is [d, n]; held transposed, [n, d], as the state is.
        A = torch.arange(1, n + 1, dtype=torch.float32)[:, None].expand(n, d)
        self.A_log = nn.Parameter(torch.log(A).contiguous())
        self.register_load_state_dict_pre_hook(self._load_fla_keys)
        self.register_state_dict_post_hook(self._save_fla_keys)

        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, hidden_size, bias=use_bias)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_SelectiveScanStep(n, d, fp32))
        self.S0 = nn.Buffer(torch.zeros(n, d), persistent=False)

    @staticmethod
    def _load_fla_keys(module, state_dict, prefix, *_hook_args):
        # FLA's A_log is [d, n]; this holds it as [n, d].
        A_log = state_dict.get(prefix + "A_log")
        if A_log is not None and A_log.shape == module.A_log.shape[::-1]:
            state_dict[prefix + "A_log"] = A_log.t().contiguous()

    @staticmethod
    def _save_fla_keys(module, state_dict, prefix, _local_metadata):
        # Static: torch marks a state-dict hook, and a bound method can't be.
        state_dict[prefix + "A_log"] = state_dict[prefix + "A_log"].t().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]
        """
        u, z = self.in_proj(x)  # [T d!] each
        u = _activation(self.hidden_act, _short_conv(self.conv1d, u))  # [T d!]

        dt, B, C = self.x_proj(u)  # [T r!], [T n!], [T n!]
        dt = F.softplus(self.dt_proj(dt))  # [T d!]

        # The log-decay of each lane and state, kept a log until the step's fp32 exp.
        # [T 1 d!] * [n d!] -> [T n d!]
        g = dt.unsqueeze(1) * -torch.exp(self.A_log)

        y: torch.Tensor = self.scan(
            [u, dt, B, C, g], self.S0, input_axis=[0] * 5, output_axis=0
        )  # [T d!]

        y = (y + u * self.D) * _activation(self.hidden_act, z)  # [T d!]
        return self.out_proj(y)  # [T hidden_size!]


class _SelectiveScanStep(nn.Module):
    """
    One timestep of Mamba's selective scan, for d lanes with state S: [n, d!].
    The read is from the old state, which keeps the state update off the
    output's critical path:

    ```
    a   = exp(g)                                  (fp32; bf16 for the read)
    w   = dt u
    y   = sum_n (a C)_n S_n + w (B . C)           == sum_n C_n S_new,n
    S   = a * S + B ⊗ w                           (fp32)
    ```

    since `S_new = a * S + B ⊗ w`. The lanes are the state's data dimension,
    so B and C, one value per state, are transposed (n lanes).
    """

    @beartype
    def __init__(self, d_state: int, d_inner: int, fp32: bool):
        super().__init__()
        self.n, self.d = d_state, d_inner
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
                  u: [d!]       the convolved input
                 dt: [d!]       time step
               B, C: [n!]
                  g: [n, d!]    log-decay
                  S: [n, d!]

        Returns:
                  y: [d!]
                  S: [n, d!]
        """
        n = self.n
        u, dt, B, C = inputs[0], inputs[1], inputs[2], inputs[3]

        a, a_read = _exp(inputs[4], self.fp32)  # [n d!]

        w = dt * u  # [d!]
        # The transpose of C, [n!] -> [n 1!], by slicing the data dimension
        # apart, so the read is a broadcast multiply and a sum over states.
        CT = torch.stack([C[i : i + 1] for i in range(n)])  # [n 1!]
        y = ((a_read * CT) * S).sum(0) + w * (B * C).sum(-1, keepdim=True)  # [d!]

        with self.fp_context():
            # B's transpose, inside the fp32 region, so that B is converted
            # once, not per slice.
            BT = torch.stack([B[i : i + 1] for i in range(n)])  # [n 1!]
            # [n d!] * [n d!] + [n 1!] * [d!] -> [n d!]
            S = a * S + BT * w

        return y, S


class _SplitLinear(nn.Module):
    """
    One of FLA's fused projections, held as one Linear per block of output
    rows. Hooks split FLA's `weight` and `bias` on load and join them on save.
    """

    @beartype
    def __init__(self, in_features: int, sizes: list[int], bias: bool):
        super().__init__()
        self.sizes = sizes
        self.parts = nn.ModuleList(nn.Linear(in_features, s, bias=bias) for s in sizes)
        self.register_load_state_dict_pre_hook(self._split_keys)
        self.register_state_dict_post_hook(self._join_keys)

    def _split_keys(self, _module, state_dict, prefix, *_hook_args):
        for name in ("weight", "bias"):
            if prefix + name in state_dict:
                wide = state_dict.pop(prefix + name)
                for i, part in enumerate(wide.split(self.sizes)):
                    state_dict[f"{prefix}parts.{i}.{name}"] = part

    @staticmethod
    def _join_keys(module, state_dict, prefix, _local_metadata):
        # Static: torch marks a state-dict hook, and a bound method can't be.
        for name in ("weight", "bias"):
            keys = [f"{prefix}parts.{i}.{name}" for i in range(len(module.sizes))]
            if keys[0] in state_dict:
                state_dict[prefix + name] = torch.cat([state_dict.pop(k) for k in keys])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        [T, in_features!] -> one [T, size!] per block
        """
        return [part(x) for part in self.parts]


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


def _activation(name: str, x: torch.Tensor) -> torch.Tensor:
    """
    FLA's ACT2FN[name], for the names Vollo supports.
    """
    if name == "relu":
        return F.relu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    return F.silu(x)  # "silu" == "swish"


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
    dim: int,
    state: int,
    layers: int,
    config: vollo_compiler.Config,
    fp32: bool = False,
) -> dict:
    input = torch.randn(2, dim)

    model = nn.Sequential().extend(
        Mamba(
            hidden_size=dim,
            state_size=state,
            intermediate_size=2 * dim,
            fp32=fp32,
        )
        for _ in range(layers)
    )

    # fp32 only when set, so the bf16 sizes keep their benchmark labels.
    meta = dict(dim=dim, state=state, layers=layers)
    if fp32:
        meta["fp32"] = fp32

    return dict(
        model=model,
        x=input,
        time_axis=0,
        quick_compile=True,
        meta=meta,
    )


SIZES = [
    dict(dim=32 * 6, state=6, layers=1),
    dict(dim=32 * 6, state=6, layers=1, fp32=True),
    # ~1M parameters baseline
    dict(dim=32 * 12, state=6 * 2, layers=1),
    dict(dim=32 * 12, state=6 * 2, layers=1, fp32=True),
    dict(dim=32 * 12, state=6 * 2, layers=2),
    dict(dim=32 * 12, state=6 * 2, layers=2, fp32=True),
    dict(dim=32 * 32, state=6 * 4, layers=1),
    dict(dim=32 * 32, state=6 * 4, layers=1, fp32=True),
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
