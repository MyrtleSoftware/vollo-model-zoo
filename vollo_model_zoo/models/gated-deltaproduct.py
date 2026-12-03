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


class GatedDeltaProduct(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: int | float = 2,
        head_dim: int = 256,
        num_heads: int = 6,
        num_v_heads: Optional[int] = None,
        use_output_gate: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        norm_eps: float = 1e-5,
        use_forget_gate: bool = True,
        allow_neg_eigval: bool = True,
        num_householder: int = 2,
        *,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's Gated DeltaProduct layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2502.10297

        Per value head, with a state S of shape [head_dim, head_v_dim], and
        n = num_householder sub-steps per token:

        ```
        q       = silu(conv(W_q x))
        k_j     = silu(conv(W_k x))_j            for j = 0 .. n-1
        v_j     = silu(conv(W_v x))_j
        q, k_j  = l2norm(q) * head_dim**-0.5, l2norm(k_j)
        beta_j  = 2 sigmoid(W_b x)_j
        g       = -exp(A_log) * softplus(W_a x + dt_bias)
        S       = exp(g) S
        S       = S + k_j (beta_j (v_j - S^T k_j))^T,  for j = 0 .. n-1
        o       = RMSNorm(S^T q) * silu(W_g x)
        y       = W_o o
        ```

        With n = 1 this is Gated DeltaNet with `allow_neg_eigval=True`.

        A trained FLA layer loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `layer_idx` and `use_short_conv` are not ported.

        Args:
            hidden_size:      Dimension of the input and output.
            expand_v:         head_v_dim = head_dim * expand_v.
            head_dim:         Dimension of each query/key head.
            num_heads:        Number of query/key heads.
            num_v_heads:      Number of value heads, a multiple of `num_heads`.
                              More value heads than query/key heads is Grouped
                              Value Attention: value head `i` shares the
                              query/key of head `i // (num_v_heads //
                              num_heads)`.
            use_output_gate:  Gate the normalised output with silu(g_proj(x)).
            conv_size:        Kernel size of the short convolutions.
            conv_bias:        Whether the short convolutions have a bias.
            norm_eps:         Epsilon of the per-head output RMSNorm.
            use_forget_gate:  Decay the state by exp(g) once per token, before
                              the first sub-step.
            allow_neg_eigval: Double beta, letting each Householder factor
                              have a negative eigenvalue.
            num_householder:  Delta-rule sub-steps per token, n.
            fp32:             (zoo) Use fp32 hidden state and decay to improve
                              accuracy.
            head_partitions:  (zoo) Split the heads into this many equal
                              groups and run group `p`'s q/k/v, recurrence,
                              output norm and gate on core `p`, or None to
                              leave placement to the compiler. Must divide
                              `num_heads`, and not exceed the target config's
                              core count.
        """
        super().__init__()

        num_v_heads = num_heads if num_v_heads is None else num_v_heads
        head_v_dim = int(head_dim * expand_v)
        # FLA's check: the product only needs to be close to an integer.
        if not math.isclose(head_dim * expand_v, head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"head_dim * expand_v must be an integer, got {head_dim} * {expand_v}"
            )
        if num_v_heads % num_heads != 0:
            raise ValueError(
                f"num_v_heads ({num_v_heads}) must be a multiple of "
                f"num_heads ({num_heads})"
            )
        if num_householder < 1:
            raise ValueError(f"num_householder ({num_householder}) must be at least 1")
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of num_heads ({num_heads})"
            )

        self.num_heads = num_heads  # H
        self.num_v_heads = num_v_heads  # HV
        self.head_k_dim = head_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.num_householder = num_householder  # n
        self.use_forget_gate = use_forget_gate
        self.allow_neg_eigval = allow_neg_eigval
        self.head_partitions = head_partitions

        H, HV, dk, dv = num_heads, num_v_heads, self.head_k_dim, self.head_v_dim
        n = num_householder

        # The groups hold FLA's q/k/v and output-gate modules, split by rows.
        P = head_partitions or 1
        self.groups = nn.ModuleList(
            _HeadGroup(
                hidden_size=hidden_size,
                num_heads=H // P,
                num_v_heads=HV // P,
                head_k_dim=dk,
                head_v_dim=dv,
                conv_size=conv_size,
                conv_bias=conv_bias,
                num_householder=n,
                use_forget_gate=use_forget_gate,
                use_output_gate=use_output_gate,
                fp32=fp32,
            )
            for _ in range(P)
        )
        self.register_load_state_dict_pre_hook(self._split_group_keys)
        self.register_state_dict_post_hook(self._join_group_keys)

        self.b_proj = nn.Linear(hidden_size, n * HV, bias=False)

        if use_forget_gate:
            self.a_proj = nn.Linear(hidden_size, HV, bias=False)
            # FLA's initialisation
            self.A_log = nn.Parameter(torch.log(torch.empty(HV).uniform_(0, 16)))
            dt = torch.exp(
                torch.rand(HV) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)
            ).clamp(min=1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        # One weight shared by every head, as FLA's (FusedRMSNormGated|RMSNorm)(dv).
        self.o_norm = nn.RMSNorm(dv, eps=norm_eps)
        self.o_proj = nn.Linear(HV * dv, hidden_size, bias=False)

        # Constants: persistent=False keeps them out of the state dict.
        if use_forget_gate:
            self.head_expand_k = nn.Buffer(_head_expand(HV, dk), persistent=False)
        self.head_expand_v = nn.Buffer(_head_expand(n * HV, dv), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        beta = torch.sigmoid(self.b_proj(x))  # [T n*HV!]
        if self.allow_neg_eigval:
            beta = beta * 2

        # Spread the per-head scalars over their heads' lanes. g stays a
        # log-decay until the step exponentiates it in fp32.
        g = None
        if self.use_forget_gate:
            dt = F.softplus(self.a_proj(x) + self.dt_bias)  # [T HV!]
            g = -torch.exp(self.A_log) * dt  # [T HV!] log-decay
            g = g @ self.head_expand_k  # [T HV!] @ [HV! HV*dk] -> [T HV*dk!]
        # [T n*HV!] @ [n*HV! n*HV*dv] -> [T n*HV*dv!]
        beta = beta @ self.head_expand_v

        # Each group takes its heads' lanes of g and beta (beta's from each of the
        # n sub-steps), on its own core.
        P, n = len(self.groups), self.num_householder
        nk = self.num_v_heads * self.head_k_dim // P
        nv = self.num_v_heads * self.head_v_dim // P
        outs = []
        for p, group in enumerate(self.groups):
            with self._on_core(p):
                # Sub-step j's beta for group p is block j * P + p.
                b = [beta[:, (j * P + p) * nv : (j * P + p + 1) * nv] for j in range(n)]
                # [T HV/P*dv!]
                o: torch.Tensor = group(
                    x,
                    None if g is None else g[:, p * nk : (p + 1) * nk],
                    torch.cat(b, dim=-1),
                    self.o_norm,
                )
            outs.append(o)

        o = torch.cat(outs, dim=-1)  # [T HV*dv!]
        return self.o_proj(o)  # [T hidden_size!]

    # FLA lays these out as n sub-steps side by side, sub-step outermost, so
    # the hooks split and join each sub-step's rows over the groups.
    _SUB_STEP_KEYS = ("k_proj", "v_proj", "k_conv1d", "v_conv1d")

    def _split_group_keys(self, _module, state_dict, prefix, *_hook_args):
        """
        Load hook: split FLA's wide tensors into each group's rows.
        """
        grouped = {name.split(".")[0] for name in self.groups[0].state_dict()}
        for key in [key for key in state_dict if key.startswith(prefix)]:
            name = key[len(prefix) :]
            if name.split(".")[0] in grouped:
                # The groups hold equal numbers of heads, so equal rows.
                sub_steps = name.split(".")[0] in self._SUB_STEP_KEYS
                n = self.num_householder if sub_steps else 1
                wide = state_dict.pop(key).unflatten(0, (n, -1))
                for p, part in enumerate(wide.chunk(len(self.groups), 1)):
                    state_dict[f"{prefix}groups.{p}.{name}"] = part.flatten(0, 1)

    @staticmethod
    def _join_group_keys(module, state_dict, prefix, _local_metadata):
        """
        Save hook: join each group's rows back into FLA's wide tensors.
        """
        # Static: torch marks a state-dict hook, and a bound method can't be.
        for name in module.groups[0].state_dict():
            sub_steps = name.split(".")[0] in module._SUB_STEP_KEYS
            n = module.num_householder if sub_steps else 1
            parts = [
                state_dict.pop(f"{prefix}groups.{p}.{name}").unflatten(0, (n, -1))
                for p in range(len(module.groups))
            ]
            state_dict[prefix + name] = torch.cat(parts, 1).flatten(0, 1)

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _HeadGroup(nn.Module):
    """
    A group of query/key heads and the value heads that read them: their
    q/k/v and output-gate projections, short convolutions and recurrence,
    which is what one core runs under `head_partitions`. The submodules carry
    FLA's names, and hold the group's rows of FLA's tensors; k and v hold
    their rows of each of the n sub-steps, side by side, sub-step outermost.
    """

    @beartype
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_size: int,
        conv_bias: bool,
        num_householder: int,
        use_forget_gate: bool,
        use_output_gate: bool,
        fp32: bool,
    ):
        super().__init__()
        self.num_heads = num_heads  # H
        self.num_v_heads = num_v_heads  # HV
        self.head_k_dim = head_k_dim  # dk
        self.head_v_dim = head_v_dim  # dv
        self.num_householder = num_householder  # n
        self.use_forget_gate = use_forget_gate
        self.use_output_gate = use_output_gate

        H, HV, dk, dv = num_heads, num_v_heads, head_k_dim, head_v_dim
        n = num_householder

        self.q_proj = nn.Linear(hidden_size, H * dk, bias=False)
        self.k_proj = nn.Linear(hidden_size, n * H * dk, bias=False)
        self.v_proj = nn.Linear(hidden_size, n * HV * dv, bias=False)
        self.q_conv1d = _ShortConvolution(H * dk, conv_size, conv_bias)
        self.k_conv1d = _ShortConvolution(n * H * dk, conv_size, conv_bias)
        self.v_conv1d = _ShortConvolution(n * HV * dv, conv_size, conv_bias)
        if use_output_gate:
            self.g_proj = nn.Linear(hidden_size, HV * dv, bias=False)

        # The step owns no parameters, so this adds no state-dict keys.
        self.scan = vollo_torch.nn.Scan(
            _GatedDeltaProductStep(HV, dk, dv, fp32, n, use_forget_gate)
        )
        self.S0 = nn.Buffer(torch.zeros(HV, dk, dv), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: torch.Tensor,
        o_norm: nn.RMSNorm,
    ) -> torch.Tensor:
        """
        Inputs:
               x: [T, hidden_size!]
               g: [T, HV*dk!]     log-decay, spread over the key lanes (None
                                  without the forget gate)
            beta: [T, n*HV*dv!]   spread over the value lanes
        Output:
               o: [T, HV*dv!]     normalised and gated, ready for o_proj
        """
        H, HV = self.num_heads, self.num_v_heads
        dk, dv, n = self.head_k_dim, self.head_v_dim, self.num_householder

        q = _short_conv(self.q_conv1d, self.q_proj(x))  # [T H*dk!]
        k = _short_conv(self.k_conv1d, self.k_proj(x))  # [T n*H*dk!]
        v = _short_conv(self.v_conv1d, self.v_proj(x))  # [T n*HV*dv!]
        q = _l2norm(q, H, dk, scale=dk**-0.5)  # [T H*dk!]
        k = _l2norm(k, n * H, dk)  # [T n*H*dk!]
        q = _repeat_heads(q, H, dk, HV // H)  # [T HV*dk!]
        k = _repeat_heads(k, n * H, dk, HV // H)  # [T n*HV*dk!]

        inputs = [q, k, v] + ([g] if self.use_forget_gate else []) + [beta]
        o: torch.Tensor = self.scan(
            inputs, self.S0, input_axis=[0] * len(inputs), output_axis=0
        )  # [T HV*dv!]

        gate = F.silu(self.g_proj(x)) if self.use_output_gate else None  # [T HV*dv!]
        o = _gated_rmsnorm(o_norm, o, gate, HV, dv)  # [T HV*dv!]
        return o


class _GatedDeltaProductStep(nn.Module):
    """
    One timestep of the gated delta product, n delta-rule sub-steps after one
    decay, for a group of h heads with state S: [h, dk, dv!]. Every read is from
    the old state, in one matmul, which keeps the state update off the output's
    critical path:

    ```
    a   = exp(g)                                  (fp32)
    r   = [a*q; a*k_0; ..; a*k_n-1] @ S           [h n+1 dk!] @ [h dk dv!]
    d_j = v_j - r_kj - sum_i<j ((k_i . k_j) beta_i) d_i
    w_j = beta_j * d_j                            the j-th delta-rule write
    o   = r_q + sum_j ((q . k_j) beta_j) d_j      == S_new^T q
    U   = [k_0 .. k_n-1] @ [w_0; ..; w_n-1]       [h dk n!] @ [h n dv!]
    S   = a * S + U                               (fp32)
    ```

    since the state sub-step j reads is `diag(a) S + sum_i<j k_i w_i^T`, and
    `(diag(a) S)^T k = S^T (a*k)`. The sub-steps then chain only through
    vectors, never through the state. The output and the chain scale d_j by
    the coefficient (q . k_j) beta_j rather than w_j by (q . k_j): the
    coefficient is ready before the read, so it takes beta's multiply off the
    path from the read to the output. The n outer products sum in one matmul
    over the sub-steps, `U = sum_j k_j w_j^T`, which the state then
    accumulates.

    Unlike Gated DeltaNet's key-lane state, this one is value-lane, so U
    transposes the keys, which need nothing from the state, rather than the n
    writes w_j, which wait for the read.
    """

    @beartype
    def __init__(
        self,
        n_heads: int,
        d_key: int,
        d_value: int,
        fp32: bool,
        num_householder: int,
        gated: bool,
    ):
        """
        num_householder: the number of sub-steps, n.
        gated: whether the step takes the log-decay g as its fourth input.
        """
        super().__init__()
        self.h, self.dk, self.dv = n_heads, d_key, d_value
        self.n = num_householder
        self.gated = gated
        self.fp32 = fp32
        self.fp_context = vollo_torch.Fp32Activations if fp32 else nullcontext

    def forward(self, inputs: list[torch.Tensor], S: torch.Tensor):
        """
        Inputs:
                  q: [h*dk!]       pre-scaled by dk**-0.5; l2-normalised
                  k: [n*h*dk!]     each sub-step's keys, l2-normalised
                  v: [n*h*dv!]
                  g: [h*dk!]       log-decay, spread over the key lanes (absent
                                   when not gated)
               beta: [n*h*dv!]     spread over the value lanes
                  S: [h, dk, dv!]

        Returns:
                  o: [h*dv!]
                  S: [h, dk, dv!]
        """
        h, dk, dv, n = self.h, self.dk, self.dv, self.n
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(n, h, dk)  # [n h dk!]
        v = inputs[2].view(n, h, dv)  # [n h dv!]
        beta = inputs[4 if self.gated else 3].view(n, h, dv)  # [n h dv!]

        if self.gated:
            a, _ = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]
            rows = [q * a] + [k[j] * a for j in range(n)]
        else:
            rows = [q] + [k[j] for j in range(n)]

        # [h n+1 dk!] @ [h dk dv!] -> [h n+1 dv!]
        r = torch.stack(rows, dim=1) @ S
        d, w = [], []
        for j in range(n):
            r_k = r[:, 1 + j]  # [h dv!]
            for i in range(j):
                r_k = r_k + ((k[i] * k[j]).sum(-1, keepdim=True) * beta[i]) * d[i]
            d.append(v[j] - r_k)  # [h dv!]
            w.append(beta[j] * d[j])  # [h dv!]
        o = r[:, 0]  # [h dv!]
        for j in range(n):
            o = o + ((q * k[j]).sum(-1, keepdim=True) * beta[j]) * d[j]

        # The keys transposed, k_j: [h dk!] -> [h dk 1!] by slicing the data
        # dimension apart, side by side: [h dk n!]. Then the n outer products
        # are one matmul, contracting the sub-steps.
        kT = torch.cat(
            [
                torch.stack([k[j][:, i : i + 1] for i in range(dk)], dim=1)
                for j in range(n)
            ],
            dim=-1,
        )
        U = kT @ torch.stack(w, dim=1)  # [h dk n!] @ [h n dv!] -> [h dk dv!]
        with self.fp_context():
            if self.gated:
                # The decay is one scalar per head, held on every key lane:
                # [h 1 1!] * [h dk dv!] -> [h dk dv!]
                S = a[:, :1].unsqueeze(1) * S
            S = S + U  # [h dk dv!]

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


def _l2norm(
    x: torch.Tensor, heads: int, dim: int, eps: float = 1e-6, scale: float = 1.0
) -> torch.Tensor:
    """
    [T, heads*dim!] -> [T, heads*dim!]: FLA's l2norm of each head,
    x / sqrt(sum(x^2) + eps), times `scale`.
    """
    x = x.reshape(-1, heads, dim)  # [T heads dim!]
    x = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)  # [T heads 1!]
    if scale != 1.0:
        x = x * scale
    return x.reshape(-1, heads * dim)  # [T heads*dim!]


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
        GatedDeltaProduct(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            expand_v=expand_v,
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
            head_dim=head_dim,
            expand_v=expand_v,
            layers=layers,
        ),
    )


SIZES = [
    dict(hidden_size=192, num_heads=6, head_dim=32, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=192, num_heads=6, head_dim=32, expand_v=1, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=384, num_heads=6, head_dim=64, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=384, num_heads=6, head_dim=64, expand_v=1, fp32=True, layers=1),
    dict(hidden_size=384, num_heads=6, head_dim=64, expand_v=1, fp32=False, layers=2),
    dict(hidden_size=384, num_heads=6, head_dim=64, expand_v=1, fp32=True, layers=2),
    dict(hidden_size=768, num_heads=12, head_dim=64, expand_v=1, fp32=False, layers=1),
    dict(hidden_size=768, num_heads=12, head_dim=64, expand_v=1, fp32=True, layers=1),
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
