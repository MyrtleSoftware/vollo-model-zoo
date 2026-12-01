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


class Mamba2(nn.Module):
    @beartype
    def __init__(
        self,
        num_heads: Optional[int] = None,
        head_dim: int = 64,
        hidden_size: int = 2048,
        state_size: int = 128,
        expand: int | float = 2,
        n_groups: int = 1,
        conv_kernel: int = 4,
        conv_init: Optional[float] = None,
        use_conv_bias: bool = True,
        hidden_act: Literal["silu", "relu"] = "silu",
        A_init_range: tuple[int | float, int | float] = (1, 16),
        D_has_hdim: bool = False,
        rmsnorm: bool = True,
        norm_before_gate: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        dt_limit: tuple[int | float, int | float] = (0.0, float("inf")),
        use_bias: bool = False,
        norm_eps: float = 1e-5,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
        distributed_norm: bool = True,
    ):
        """
        FLA's Mamba-2 layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2405.21060

        Per head, with a state S of shape [head_dim, state_size]:

        ```
        z, x, B, C, dt = W_in x
        x, B, C = silu(conv(x)), silu(conv(B)), silu(conv(C))
        dt      = softplus(dt + dt_bias)
        a       = exp(dt * -exp(A_log))              one decay per head
        S       = a S + (dt x) ⊗ B
        y       = S C + D x
        o       = W_out RMSNorm(y * silu(z))
        ```

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `chunk_size`, `layer_idx` and `backend` are not ported.
          - `n_groups` must be 1.
          - `hidden_act` is limited to "silu" and "relu".

        Args:
            num_heads:        Number of heads, or None to infer it as
                              expand * hidden_size / head_dim.
            head_dim:         Dimension of each head.
            hidden_size:      Dimension of the input and output.
            state_size:       Dimension of each head's state per lane.
            expand:           Inner width = expand * hidden_size.
            n_groups:         Groups of heads sharing B and C; must be 1.
            conv_kernel:      Kernel size of the short convolution.
            conv_init:        If set, the convolution's initial weights are
                              uniform in [-conv_init, conv_init].
            use_conv_bias:    Whether the short convolution has a bias.
            hidden_act:       Activation after the convolution, and on the
                              gate without the norm: "silu" or "relu".
            A_init_range:     Range of the initial A = exp(A_log).
            D_has_hdim:       Hold D per lane rather than per head.
            rmsnorm:          Normalise the gated output with an RMSNorm.
            norm_before_gate: Normalise y, then gate it, rather than the
                              other way round.
            dt_min:           Initial time steps are log-uniform in
                              [dt_min, dt_max].
            dt_max:           See dt_min.
            dt_init_floor:    Lower bound on the initial time steps.
            dt_limit:         Bounds the time step is clamped to.
            use_bias:         Whether in_proj and out_proj have biases.
            norm_eps:         Epsilon of the output RMSNorm.
            fp32:             (zoo) Use fp32 hidden state and decay to improve
                              accuracy.
            head_partitions:  (zoo) Split the heads into this many groups,
                              differing by at most one head, and run group
                              `p`'s projections, convolution and recurrence
                              on core `p`, or None to leave placement to the
                              compiler. Must not exceed the number of heads or
                              the target config's core count.
            distributed_norm: (zoo) With `head_partitions`, also run each
                              group's share of the norm and out_proj on its
                              core, so only partial sums cross cores.
        """
        super().__init__()

        intermediate_size = int(expand * hidden_size)
        # FLA's checks.
        if intermediate_size % head_dim != 0:
            raise ValueError(
                f"expand * hidden_size ({intermediate_size}) must be divisible by "
                f"head_dim ({head_dim})"
            )
        inferred = intermediate_size // head_dim
        if num_heads is not None and num_heads not in (0, inferred):
            raise ValueError(
                f"num_heads * head_dim ({num_heads * head_dim}) must equal "
                f"expand * hidden_size ({intermediate_size})"
            )
        num_heads = inferred
        if n_groups != 1:
            raise ValueError(f"n_groups ({n_groups}) must be 1")
        if head_partitions is not None and not 1 <= head_partitions <= num_heads:
            raise ValueError(
                f"head_partitions ({head_partitions}) must be between 1 and "
                f"num_heads ({num_heads})"
            )

        self.intermediate_size = intermediate_size  # D
        self.num_heads = num_heads  # H
        self.head_dim = head_dim  # p
        self.ssm_state_size = state_size  # n
        self.hidden_act = hidden_act
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.norm_eps = norm_eps
        self.head_partitions = head_partitions
        # With one group, the distributed norm is the wide one.
        self.distributed_norm = distributed_norm and head_partitions is not None

        H, n = num_heads, state_size

        # FLA's initialisation
        dt = torch.exp(
            torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        dt_bias = dt + torch.log(-torch.expm1(-dt))
        A_log = torch.log(torch.empty(H).uniform_(*A_init_range))

        # Each group holds its heads' rows of FLA's z, x and dt projections,
        # x convolution, dt_bias, A_log and D; B and C are shared by every
        # head, so they stay here.
        self.head_splits = [
            len(c) for c in torch.arange(H).tensor_split(head_partitions or 1)
        ]
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=h,
                head_dim=head_dim,
                state_size=n,
                conv_kernel=conv_kernel,
                use_conv_bias=use_conv_bias,
                use_bias=use_bias,
                hidden_act=hidden_act,
                D_has_hdim=D_has_hdim,
                dt_limit=dt_limit,
                rmsnorm=rmsnorm,
                norm_before_gate=norm_before_gate,
                distributed_norm=self.distributed_norm,
                fp32=fp32,
                dt_bias=dt_b,
                A_log=A_l,
                conv_init=conv_init,
            )
            for h, dt_b, A_l in zip(
                self.head_splits,
                dt_bias.split(self.head_splits),
                A_log.split(self.head_splits),
            )
        )
        self.bc_proj = _SplitLinear(hidden_size, [n, n], bias=use_bias)
        self.b_conv1d = _ShortConvolution(n, conv_kernel, use_conv_bias, None)
        self.c_conv1d = _ShortConvolution(n, conv_kernel, use_conv_bias, None)
        self.register_load_state_dict_pre_hook(self._split_fla_keys)
        self.register_state_dict_post_hook(self._join_fla_keys)

        if self.distributed_norm:
            # out_proj's bias is added once, after the groups' partial sums.
            self.out_bias = nn.Parameter(torch.zeros(hidden_size)) if use_bias else None
        else:
            if rmsnorm:
                self.norm = nn.RMSNorm(intermediate_size, eps=norm_eps)
            self.out_proj = nn.Linear(intermediate_size, hidden_size, bias=use_bias)

        if conv_init is not None:
            for conv in (self.b_conv1d, self.c_conv1d):
                nn.init.uniform_(conv.conv.weight, -conv_init, conv_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scans, which stream over T.
        """
        B, C = self.bc_proj(x)  # [T n!] each
        B = _activation(self.hidden_act, _short_conv(self.b_conv1d, B))  # [T n!]
        C = _activation(self.hidden_act, _short_conv(self.c_conv1d, C))  # [T n!]
        BC = (B * C).sum(-1, keepdim=True)  # [T 1!]

        if not self.distributed_norm:
            ts, gates = [], []
            for p, group in enumerate(self.groups):
                with self._on_core(p):
                    # [T Hp*p!] each
                    t, gate = group(x, B, C, BC)
                ts.append(t)
                gates.append(gate)

            t = torch.cat(ts, dim=-1)  # [T D!]
            if self.rmsnorm:
                t = self.norm(t)
                if self.norm_before_gate:
                    t = t * torch.cat(gates, dim=-1)
            return self.out_proj(t)  # [T hidden_size!]

        # The norm's 1/rms is one scalar per token, and out_proj is linear,
        # so it factors out of the projection:
        #
        #   W (t * w / rms) = (1 / rms) * sum_p W_p (t_p * w_p)
        #
        # Each group then contributes its sum of squares and a partial
        # projection, and only those cross cores.
        ss_parts, partials = [], []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # [T hidden_size!], [T 1!]
                partial, ss = group(x, B, C, BC)
            partials.append(partial)
            ss_parts.append(ss)

        out = _tree_sum(partials)
        if self.rmsnorm:
            # One cross-core concatenation and one sum, rather than a chain
            # of cross-core adds.
            ss = torch.cat(ss_parts, dim=-1).sum(-1, keepdim=True)  # [T 1!]
            out = out * torch.rsqrt(ss * (1 / self.intermediate_size) + self.norm_eps)
        if self.out_bias is not None:
            out = out + self.out_bias
        return out

    def _split_fla_keys(self, _module, state_dict, prefix, *_hook_args):
        """
        Load hook: split FLA's fused in_proj and conv1d, and its per-head
        parameters, into each group's rows.
        """
        D, H, n = self.intermediate_size, self.num_heads, self.ssm_state_size
        lanes = [h * self.head_dim for h in self.head_splits]

        def pop(name):
            return state_dict.pop(prefix + name, None)

        for name in ("weight", "bias"):
            fused = pop(f"in_proj.{name}")
            if fused is not None:
                z, x, B, C, dt = fused.split([D, D, n, n, H])
                state_dict[f"{prefix}bc_proj.{name}"] = torch.cat([B, C])
                for p, (zp, xp, dtp) in enumerate(
                    zip(z.split(lanes), x.split(lanes), dt.split(self.head_splits))
                ):
                    state_dict[f"{prefix}groups.{p}.in_proj.{name}"] = torch.cat(
                        [zp, xp, dtp]
                    )
            fused = pop(f"conv1d.{name}")
            if fused is not None:
                x, B, C = fused.split([D, n, n])
                state_dict[f"{prefix}b_conv1d.{name}"] = B
                state_dict[f"{prefix}c_conv1d.{name}"] = C
                for p, xp in enumerate(x.split(lanes)):
                    state_dict[f"{prefix}groups.{p}.conv1d.{name}"] = xp

        for name in ("dt_bias", "A_log", "D"):
            wide = pop(name)
            if wide is not None:
                per_lane = name == "D" and self.D_has_hdim
                sizes = lanes if per_lane else self.head_splits
                for p, part in enumerate(wide.split(sizes)):
                    if name == "D" and not per_lane:
                        part = part.unsqueeze(-1)  # [h] -> [h, 1]
                    state_dict[f"{prefix}groups.{p}.{name}"] = part

        if self.distributed_norm:
            weight = pop("norm.weight")
            if weight is not None:
                for p, part in enumerate(weight.split(lanes)):
                    state_dict[f"{prefix}groups.{p}.norm_weight"] = part
            weight = pop("out_proj.weight")
            if weight is not None:
                for p, part in enumerate(weight.split(lanes, dim=1)):
                    state_dict[f"{prefix}groups.{p}.out_proj.weight"] = part
            bias = pop("out_proj.bias")
            if bias is not None:
                state_dict[prefix + "out_bias"] = bias

    @staticmethod
    def _join_fla_keys(module, state_dict, prefix, _local_metadata):
        """
        Save hook: join the groups' rows back into FLA's fused in_proj and
        conv1d and its per-head parameters.
        """
        # Static: torch marks a state-dict hook, and a bound method can't be.
        P = len(module.groups)
        lanes = [h * module.head_dim for h in module.head_splits]

        def pop(name):
            return state_dict.pop(prefix + name)

        def per_group(name):
            return [pop(f"groups.{p}.{name}") for p in range(P)]

        for name in ("weight", "bias"):
            if f"{prefix}bc_proj.{name}" in state_dict:
                parts = per_group(f"in_proj.{name}")
                B, C = pop(f"bc_proj.{name}").chunk(2)
                state_dict[f"{prefix}in_proj.{name}"] = torch.cat(
                    [part[:d] for part, d in zip(parts, lanes)]
                    + [part[d : 2 * d] for part, d in zip(parts, lanes)]
                    + [B, C]
                    + [part[2 * d :] for part, d in zip(parts, lanes)]
                )
            if f"{prefix}b_conv1d.{name}" in state_dict:
                state_dict[f"{prefix}conv1d.{name}"] = torch.cat(
                    per_group(f"conv1d.{name}")
                    + [pop(f"b_conv1d.{name}"), pop(f"c_conv1d.{name}")]
                )

        for name in ("dt_bias", "A_log", "D"):
            # A per-head D is held as [h, 1]; FLA's is [h].
            state_dict[prefix + name] = torch.cat(per_group(name)).flatten()

        if module.distributed_norm:
            if module.rmsnorm:
                state_dict[prefix + "norm.weight"] = torch.cat(per_group("norm_weight"))
            state_dict[prefix + "out_proj.weight"] = torch.cat(
                per_group("out_proj.weight"), dim=1
            )
            if module.out_bias is not None:
                state_dict[prefix + "out_proj.bias"] = pop("out_bias")

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _HeadGroup(nn.Module):
    """
    A group of heads: their rows of the z, x and dt projections, their x
    convolution and their recurrence, which is what one core runs under
    `head_partitions`; and, with `distributed_norm`, their share of the norm
    and out_proj.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        conv_kernel: int,
        use_conv_bias: bool,
        use_bias: bool,
        hidden_act: str,
        D_has_hdim: bool,
        dt_limit: tuple[int | float, int | float],
        rmsnorm: bool,
        norm_before_gate: bool,
        distributed_norm: bool,
        fp32: bool,
        dt_bias: torch.Tensor,
        A_log: torch.Tensor,
        conv_init: Optional[float],
    ):
        """
        dt_bias, A_log: the group's slices of FLA's initial values.
        """
        super().__init__()
        self.num_heads = num_heads  # h
        self.head_dim = head_dim  # p
        self.hidden_act = hidden_act
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.distributed_norm = distributed_norm
        self.dt_limit = None if tuple(dt_limit) == (0.0, float("inf")) else dt_limit

        h, d, n = num_heads, num_heads * head_dim, state_size

        self.in_proj = _SplitLinear(hidden_size, [d, d, h], bias=use_bias)
        self.conv1d = _ShortConvolution(d, conv_kernel, use_conv_bias, None)
        if conv_init is not None:
            nn.init.uniform_(self.conv1d.conv.weight, -conv_init, conv_init)
        self.dt_bias = nn.Parameter(dt_bias.clone())
        self.A_log = nn.Parameter(A_log.clone())
        # FLA's per-head D is [h]; held as [h, 1], to multiply each head's
        # lanes (a parameter cannot be reshaped in forward).
        self.D = nn.Parameter(torch.ones(d) if D_has_hdim else torch.ones(h, 1))
        if distributed_norm:
            if rmsnorm:
                self.norm_weight = nn.Parameter(torch.ones(d))
            self.out_proj = nn.Linear(d, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        self.head_expand = nn.Buffer(_head_expand(h, head_dim), persistent=False)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(_Mamba2Step(h, head_dim, n, fp32))
        self.S0 = nn.Buffer(torch.zeros(d, n), persistent=False)

    def forward(
        self, x: torch.Tensor, B: torch.Tensor, C: torch.Tensor, BC: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Inputs:
                  x: [T, hidden_size!]
               B, C: [T, n!]
                 BC: [T, 1!]            B . C
        Outputs, with distributed_norm:
            partial: [T, hidden_size!]  the group's share of out_proj, before
                                        the norm's 1/rms
                 ss: [T, 1!]            its sum of squares for the norm, or
                                        None without the norm
        Outputs, otherwise:
                  t: [T, h*p!]          ready for the norm: gated unless
                                        norm_before_gate
               gate: [T, h*p!]          silu(z) with norm_before_gate, else
                                        None
        """
        z, u, dt = self.in_proj(x)  # [T h*p!], [T h*p!], [T h!]
        u = _activation(self.hidden_act, _short_conv(self.conv1d, u))  # [T h*p!]
        dt = F.softplus(dt + self.dt_bias)  # [T h!]
        if self.dt_limit is not None:
            dt = torch.clamp(dt, *self.dt_limit)
        g = dt * -torch.exp(self.A_log)  # [T h!] log-decay

        # [T h!] @ [h! h*p] -> [T h*p!]
        dt = dt @ self.head_expand
        w = dt * u  # dt x
        # The current token's term and D's skip connection, which need nothing
        # from the state: dt x (B . C) + D x.
        if self.D_has_hdim:
            Du = u * self.D  # [T h*p!]
        else:
            h, p = self.num_heads, self.head_dim
            Du = (u.reshape(-1, h, p) * self.D).reshape(-1, h * p)  # [T h*p!]
        instant = w * BC + Du  # [T h*p!]

        y: torch.Tensor = self.scan(
            [w, B, C, g], self.S0, input_axis=[0] * 4, output_axis=0
        )  # [T h*p!]
        y = y + instant

        if not self.rmsnorm:
            t, gate = y * _activation(self.hidden_act, z), None
        elif self.norm_before_gate:
            t, gate = y, F.silu(z)
        else:
            t, gate = y * F.silu(z), None
        if not self.distributed_norm:
            return t, gate

        ss = None
        if self.rmsnorm:
            ss = (t * t).sum(-1, keepdim=True)  # [T 1!]
            t = t * self.norm_weight
        if gate is not None:
            t = t * gate
        return self.out_proj(t), ss


class _Mamba2Step(nn.Module):
    """
    One timestep of Mamba-2's state space recurrence, for a group of h heads
    of p lanes, d = h p, with state S: [d!, n]. The read is from the old
    state, which keeps the state update off the output's critical path:

    ```
    a   = exp(g)                                  (fp32), one per head
    y   = a (S C)                                 [d! n] @ [n!]
    S   = a S + w ⊗ B                             (fp32)
    ```

    since `S_new C = a (S C) + w (B . C)`, and the caller adds the current
    token's term, `w (B . C)`, with D's skip connection. The decay multiplies
    the state, so it is spread over its head's lanes inside the fp32 region,
    by slicing the data dimension apart; the read takes a bf16 copy.
    """

    @beartype
    def __init__(self, n_heads: int, d_head: int, d_state: int, fp32: bool):
        super().__init__()
        self.h, self.p, self.n = n_heads, d_head, d_state
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
                  w: [d!]       dt x
               B, C: [n!]
                  g: [h!]       log-decay
                  S: [d!, n]

        Returns:
                  y: [d!]
                  S: [d!, n]
        """
        n = self.n
        w, B, C = inputs[0], inputs[1], inputs[2]

        a, _ = _exp(inputs[3], self.fp32)  # [h!]
        with self.fp_context():
            a_state = self._broadcast_heads(a)  # [d!]
        # The read's decay: a bf16 copy.
        a_read = self._broadcast_heads(a) if self.fp32 else a_state  # [d!]

        # [d! n] @ [n!] -> [d!]
        y = a_read * (S @ C)

        with self.fp_context():
            # B's transpose, [n!] -> [1! n], inside the fp32 region, so that B
            # is converted once, not per slice.
            BT = torch.stack([B[i : i + 1] for i in range(n)], dim=1)
            # [d! 1] * [d! n] + [d! 1] * [1! n] -> [d! n]
            S = a_state.unsqueeze(-1) * S + w.unsqueeze(-1) * BT

        return y, S

    def _broadcast_heads(self, v: torch.Tensor) -> torch.Tensor:
        """
        [h!] -> [d!]: each head's scalar over its lanes, by slicing, not a matmul.
        """
        return torch.cat(
            [torch.broadcast_to(v[i : i + 1], (self.p,)) for i in range(self.h)],
            dim=-1,
        )


def _tree_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """
    Sum per-core partials pairwise rather than in a chain, so the cross-core
    reduction is log-depth.
    """
    while len(parts) > 1:
        parts = [
            parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i]
            for i in range(0, len(parts), 2)
        ]
    return parts[0]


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
    head_dim: int,
    state_size: int,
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
        Mamba2(
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            state_size=state_size,
            expand=num_heads * head_dim / hidden_size,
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
        quick_compile=True,
        meta=dict(
            fp32=fp32,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            state_size=state_size,
            layers=layers,
        ),
    )


SIZES = [
    # The heads' inner width is half hidden_size: FLA's expand=2 leaves no size
    # near 1M parameters with six 64-lane heads.
    dict(
        hidden_size=384, num_heads=6, head_dim=32, state_size=64, fp32=False, layers=1
    ),
    dict(hidden_size=384, num_heads=6, head_dim=32, state_size=64, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(
        hidden_size=768, num_heads=6, head_dim=64, state_size=64, fp32=False, layers=1
    ),
    dict(hidden_size=768, num_heads=6, head_dim=64, state_size=64, fp32=True, layers=1),
    dict(
        hidden_size=768, num_heads=6, head_dim=64, state_size=64, fp32=False, layers=2
    ),
    dict(hidden_size=768, num_heads=6, head_dim=64, state_size=64, fp32=True, layers=2),
    dict(
        hidden_size=1536, num_heads=12, head_dim=64, state_size=64, fp32=False, layers=1
    ),
    dict(
        hidden_size=1536, num_heads=12, head_dim=64, state_size=64, fp32=True, layers=1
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
