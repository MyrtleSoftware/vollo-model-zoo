# /// script
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

from contextlib import nullcontext
from typing import Optional

import torch
import vollo_compiler
import vollo_torch
from beartype import beartype
from tabulate import tabulate
from torch import nn


class RWKV7Attention(nn.Module):
    @beartype
    def __init__(
        self,
        hidden_size: int = 1024,
        head_dim: Optional[int] = 64,
        num_heads: Optional[int] = None,
        decay_low_rank_dim: Optional[int] = None,
        gate_low_rank_dim: Optional[int] = None,
        a_low_rank_dim: Optional[int] = None,
        v_low_rank_dim: Optional[int] = None,
        norm_eps: float = 1e-5,
        layer_idx: int = 0,
        *,
        key_dim: Optional[int] = None,
        fp32: bool = True,
        head_partitions: Optional[int] = None,
    ):
        """
        FLA's RWKV-7 time-mixing layer, see:

            - https://github.com/fla-org/flash-linear-attention
            - https://arxiv.org/abs/2503.14456

        Per head, with a state S of shape [head_dim, head_dim]:

        ```
        xc      = x + (x_{t-1} - x) * x_c             for c in r, w, k, v, a, g
        r, k, v = W_r xr, W_k xk, W_v xv
        v       = v + (v_first - v) * sigmoid(v_lora(xv))   after the first layer
        w       = -exp(-0.5) * sigmoid(w_lora(xw))    (w_lora has a tanh)
        a       = sigmoid(a_lora(xa))
        g       = g_lora(xg)                          (g_lora has a sigmoid)
        kk      = l2norm(k * k_k)
        k       = k * (1 + (a - 1) * k_a)
        S       = diag(exp(w)) S - (kk * a) (S^T kk)^T + k v^T
        o       = GroupNorm(S^T r)
        y       = W_o ((o + ((r * k * r_k) . 1) v) * g)
        ```

        where v_first is the first layer's v. A trained FLA layer, built here
        with the same `layer_idx`, loads directly:

        ```python
        model.load_state_dict(fla_layer.state_dict(), strict=True)
        ```

        Differences from FLA:

          - `mode`, `num_hidden_layers`, `fuse_norm`, `value_dim` and
            `elementwise_affine=False` are not ported.
          - `layer_idx` defaults to 0, the first layer.
          - `forward` takes and returns no v_first: `forward_with_v_first`
            does, as FLA's `forward` does.

        Args:
            hidden_size:        Dimension of the input and output, and of
                                the keys unless `key_dim` is set.
            head_dim:           Dimension of each key head; the number of
                                heads is the key width // head_dim. Takes
                                precedence over `num_heads`, as in FLA.
            num_heads:          Number of heads, used when `head_dim` is None.
            decay_low_rank_dim: Rank of w_lora (default: FLA's formula).
            gate_low_rank_dim:  Rank of g_lora (default: FLA's formula).
            a_low_rank_dim:     Rank of a_lora (default: FLA's formula).
            v_low_rank_dim:     Rank of v_lora, after the first layer
                                (default: FLA's formula).
            norm_eps:           The output GroupNorm's epsilon is
                                head_dim * norm_eps.
            layer_idx:          Index of this layer in the stack; every layer
                                after the first blends its values towards the
                                first layer's.
            key_dim:            (zoo) Width of the keys and values, a
                                multiple of the head width, or None for
                                hidden_size, as in FLA.
            fp32:               (zoo) Use fp32 hidden state and decay to improve
                                accuracy.
            head_partitions:    (zoo) Split the heads into this many equal
                                groups and run group `p`'s recurrence and
                                output norm on core `p`, or None to leave
                                placement to the compiler. Must divide the
                                number of heads, and not exceed the target
                                config's core count.
        """
        super().__init__()

        # FLA's head arithmetic over the key width: head_dim wins over num_heads.
        if key_dim is not None and key_dim < 1:
            raise ValueError(f"key_dim ({key_dim}) must be positive")
        width = hidden_size if key_dim is None else key_dim
        name = "hidden_size" if key_dim is None else "key_dim"
        if head_dim is not None:
            if width % head_dim != 0:
                raise ValueError(
                    f"{name} ({width}) must be divisible by head_dim ({head_dim})"
                )
            num_heads = width // head_dim
        elif num_heads is not None:
            if width % num_heads != 0:
                raise ValueError(
                    f"{name} ({width}) must be divisible by num_heads ({num_heads})"
                )
            head_dim = width // num_heads
        else:
            raise ValueError("Either head_dim or num_heads must be specified")
        if head_partitions is not None and (
            head_partitions < 1 or num_heads % head_partitions != 0
        ):
            raise ValueError(
                f"head_partitions ({head_partitions}) must be a positive divisor "
                f"of the number of heads ({num_heads})"
            )

        # FLA's low-rank dims, wider for heads over 64.
        factor = head_dim / 64
        if decay_low_rank_dim is None:
            r = 2.5 * hidden_size**0.5 * factor
            decay_low_rank_dim = max(32, int(round(r / 32) * 32))
        if gate_low_rank_dim is None:
            r = 5 * hidden_size**0.5
            gate_low_rank_dim = max(32, int(round(r / 32) * 32))
        if a_low_rank_dim is None:
            r = 2.5 * hidden_size**0.5 * factor
            a_low_rank_dim = max(32, int(round(r / 32) * 32))
        if v_low_rank_dim is None:
            r = 1.7 * hidden_size**0.5 * factor
            v_low_rank_dim = max(32, int(round(r / 32) * 32))

        self.hidden_size = hidden_size  # D
        self.num_heads = num_heads  # H
        self.head_dim = head_dim  # dk
        self.head_v_dim = head_dim  # dv, == dk without FLA's value_dim
        self.head_partitions = head_partitions
        self.layer_idx = layer_idx

        H, D, dk, dv = num_heads, hidden_size, head_dim, self.head_v_dim

        # FLA's layer-0 initialisation. The token-shift mixes are [1, 1, D], as in FLA.
        ddd = (torch.arange(D) / D).reshape(1, 1, D)
        self.x_r = nn.Parameter(1 - ddd**0.2)
        self.x_w = nn.Parameter(1 - ddd**0.9)
        self.x_k = nn.Parameter(1 - ddd**0.7)
        self.x_v = nn.Parameter(1 - ddd**0.7)
        self.x_a = nn.Parameter(1 - ddd**0.9)
        self.x_g = nn.Parameter(1 - ddd**0.2)

        self.k_k = nn.Parameter(0.71 - 0.1 * torch.linspace(-0.5, 0.5, H * dk))
        self.k_a = nn.Parameter(torch.full((H * dk,), 1.02))
        self.r_k = nn.Parameter(torch.full((H, dk), -0.04))

        self.r_proj = nn.Linear(D, H * dk, bias=False)
        self.k_proj = nn.Linear(D, H * dk, bias=False)
        self.v_proj = nn.Linear(D, H * dv, bias=False)
        self.o_proj = nn.Linear(H * dv, D, bias=False)

        self.w_lora = _LoRA(D, H * dk, decay_low_rank_dim, nn.Tanh())
        if layer_idx != 0:
            self.v_lora = _LoRA(D, H * dv, v_low_rank_dim, _NoAct())
        self.a_lora = _LoRA(D, H * dk, a_low_rank_dim, _NoAct())
        self.g_lora = _LoRA(D, H * dv, gate_low_rank_dim, nn.Sigmoid(), bias=False)

        # elementwise_affine=False is not ported: see "Differences from FLA".
        self.g_norm = _GroupNorm(H, dv, dk * norm_eps)

        # Constants: persistent=False keeps them out of the state dict.
        self.x0 = nn.Buffer(torch.zeros(D), persistent=False)
        self.S0 = nn.Buffer(torch.zeros(H, dk, dv), persistent=False)
        # v @ center subtracts each head's mean from its lanes.
        self.center = nn.Buffer(torch.eye(dv) - 1 / dv, persistent=False)

        self.shift = vollo_torch.nn.Scan(_TokenShiftStep())

        # One Scan per group of heads. The steps own no parameters, so this
        # adds no state-dict keys.
        P = head_partitions or 1
        self.scans = nn.ModuleList(
            vollo_torch.nn.Scan(_DPLRDeltaRuleStep(H // P, dk, dv, fp32))
            for _ in range(P)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: [T, hidden_size!]
        Output:
            y: [T, hidden_size!]

        Every layer after the first also takes the first layer's v: see
        `forward_with_v_first`.
        """
        return self.forward_with_v_first(x)[0]

    def forward_with_v_first(
        self, x: torch.Tensor, v_first: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
                  x: [T, hidden_size!]
            v_first: [T, H*dv!]   the first layer's v, for every later layer
        Output:
                  y: [T, hidden_size!]
            v_first: [T, H*dv!]   this layer's v if it is the first, else as
                                  given, as FLA's layer returns it

        Every activation is 2D [T, features!] up to the Scan, which streams over T.
        """
        if self.layer_idx != 0 and v_first is None:
            raise ValueError("every layer after the first takes v_first")
        H, D, dk, dv = self.num_heads, self.hidden_size, self.head_dim, self.head_v_dim

        # The token shift, x_{t-1} - x_t with x_{-1} = 0. A [1, 1, D] mix
        # broadcasts to [1, T, D], which the reshape undoes.
        shifted = self.shift(x, self.x0, input_axis=0, output_axis=0)  # [T D!]
        delta = shifted - x  # [T D!]
        xr = (x + delta * self.x_r).reshape(-1, D)  # [T D!]
        xw = (x + delta * self.x_w).reshape(-1, D)  # [T D!]
        xk = (x + delta * self.x_k).reshape(-1, D)  # [T D!]
        xv = (x + delta * self.x_v).reshape(-1, D)  # [T D!]
        xa = (x + delta * self.x_a).reshape(-1, D)  # [T D!]
        xg = (x + delta * self.x_g).reshape(-1, D)  # [T D!]

        r = self.r_proj(xr)  # [T H*dk!]
        k = self.k_proj(xk)  # [T H*dk!]
        v = self.v_proj(xv)  # [T H*dv!]
        if self.layer_idx == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v_lora(xv))  # [T H*dv!]
        a = torch.sigmoid(self.a_lora(xa))  # [T H*dk!]
        w = -0.6065306597126334 * torch.sigmoid(self.w_lora(xw))  # [T H*dk!]

        # FLA's F.normalize, x / max(|x|, 1e-12): with eps = 1e-12**2 inside
        # the root, the same in fp32 unless a head's norm is below ~1e-9.
        kk = _l2norm(k * self.k_k, H, dk, eps=1e-24)  # [T H*dk!]
        k = k + k * (a - 1) * self.k_a  # [T H*dk!]
        b = kk * a  # [T H*dk!] what the erase writes back

        # Each group's lanes are sliced from the wide activations; its
        # recurrence and per-head norm run on its core.
        h = H // len(self.scans)  # heads per group
        outs = []
        for p, scan in enumerate(self.scans):
            fk = slice(p * h * dk, (p + 1) * h * dk)
            fv = slice(p * h * dv, (p + 1) * h * dv)
            with self._on_core(p):
                vc = (v[:, fv].reshape(-1, h, dv) @ self.center).reshape(-1, h * dv)
                o: torch.Tensor = scan(
                    [r[:, fk], k[:, fk], vc, w[:, fk], kk[:, fk], b[:, fk]],
                    self.S0[p * h : (p + 1) * h],  # [h dk dv!]
                    input_axis=[0] * 6,
                    output_axis=0,
                )  # [T h*dv!]
                outs.append(self.g_norm.normalize(o, h))  # [T h*dv!]

        o = self.g_norm(torch.cat(outs, dim=-1))  # [T H*dv!]
        g = self.g_lora(xg)  # [T H*dv!]

        # FLA's gate_output_correction: a per-head bonus (r * k * r_k) . 1, a
        # reduction, so [T H 1!], which broadcasts over the value lanes.
        rk = r.reshape(-1, H, dk) * k.reshape(-1, H, dk)  # [T H dk!]
        bonus = (rk * self.r_k).sum(-1, keepdim=True)  # [T H 1!]
        bonus = (bonus * v.reshape(-1, H, dv)).reshape(-1, H * dv)  # [T H*dv!]
        return self.o_proj((o + bonus) * g), v_first  # [T D!], [T H*dv!]

    def _on_core(self, p: int):
        """
        Pin group p to core p, if it is one of the `head_partitions`.
        """
        if p < (self.head_partitions or 0):
            return vollo_torch.CorePartition([p])
        return nullcontext()


class _Stack(nn.Sequential):
    """
    RWKV-7 layers one after the other, the first passing its values to the
    rest, as FLA's model does.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, v_first = self[0].forward_with_v_first(x)
        for layer in self[1:]:
            x, _ = layer.forward_with_v_first(x, v_first)
        return x


class _DPLRDeltaRuleStep(nn.Module):
    """
    One timestep of RWKV-7's diagonal-plus-low-rank delta rule, for a group of h
    heads with state S: [h, dk, dv!]. Every read is from the old state, in one
    matmul, which keeps the state update off the output's critical path:

    ```
    a   = exp(g)                                  (fp32; bf16 for the read)
    r   = [a*q; kk] @ S                           [h 2 dk!] @ [h dk dv!]
    w   = r_kk                                    == S^T kk, what is erased
    o   = r_q - (q . b) w + (q . k) v             == S_new^T q
    U   = [b, k] @ [-w; v]                        [h dk 2!] @ [h 2 dv!]
    S   = a * S + U                               (fp32)
    ```

    since `S_new = diag(a) S - b (S^T kk)^T + k v^T`, and
    `(diag(a) S)^T q = S^T (a*q)`. v arrives centred per head, so S's rows and o
    have zero mean. As in FLA's kernel, the erase reads the undecayed state. The
    erase and the write, `U = -b w^T + k v^T`, are one matmul over the two
    rank-1 terms, which the state then accumulates. The state's data dimension
    is the value lanes, so b, k and the per-key-lane decay a are the operands
    transposed.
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
               q, k: [h*dk!]       FLA's r (receptance) and k
                  v: [h*dv!]
                  g: [h*dk!]       log-decay, FLA's w
                 kk: [h*dk!]       the erase key, l2-normalised
                  b: [h*dk!]       kk * a, the erase's write-back
                  S: [h, dk, dv!]

        Returns:
                  o: [h*dv!]
                  S: [h, dk, dv!]
        """
        h, dk, dv = self.h, self.dk, self.dv
        q = inputs[0].view(h, dk)  # [h dk!]
        k = inputs[1].view(h, dk)  # [h dk!]
        v = inputs[2].view(h, dv)  # [h dv!]
        kk = inputs[4].view(h, dk)  # [h dk!]
        b = inputs[5].view(h, dk)  # [h dk!]

        a, a_read = _exp(inputs[3].view(h, dk), self.fp32)  # [h dk!]

        # [h 2 dk!] @ [h dk dv!] -> [h 2 dv!]
        r = torch.stack([q * a_read, kk], dim=1) @ S

        w = r[:, 1]  # [h dv!]
        o = r[:, 0] - (q * b).sum(-1, keepdim=True) * w  # [h dv!]
        o = o + (q * k).sum(-1, keepdim=True) * v  # [h dv!]

        # The transposes, [h dk!] -> [h dk 1!], by slicing the data dimension
        # apart; b and k side by side, [h dk 2!], make the two outer products
        # one matmul, contracting the pair.
        bT = torch.stack([b[:, i : i + 1] for i in range(dk)], dim=1)
        kT = torch.stack([k[:, i : i + 1] for i in range(dk)], dim=1)
        bk = torch.cat([bT, kT], dim=-1)  # [h dk 2!]
        U = bk @ torch.stack([-w, v], dim=1)  # [h dk 2!] @ [h 2 dv!] -> [h dk dv!]
        with self.fp_context():
            aT = torch.stack([a[:, i : i + 1] for i in range(dk)], dim=1)  # [h dk 1!]
            S = aT * S + U  # [h dk 1!] * [h dk dv!] + [h dk dv!]

        return o.reshape(h * dv), S


class _TokenShiftStep(nn.Module):
    """
    RWKV's token shift as a Scan whose state is the previous token: outputs
    x_{t-1} and carries x_t.
    """

    def forward(self, x: torch.Tensor, prev: torch.Tensor):
        return prev, x  # [D!], [D!]


class _NoAct(nn.Module):
    """
    nn.Identity, which Vollo does not support, in FLA's LoRA.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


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


class _GroupNorm(nn.Module):
    """
    FLA's output GroupNorm, one group per head, on [T, heads*dim!], which
    Vollo cannot run as one op: an RMSNorm of each head without parameters
    (`normalize`, FLA's LayerNorm, as the layer centres each head's values),
    run per group of heads on that group's core, then FLA's per-channel
    affine (keys `weight`, `bias`) on the concatenation (`forward`), as its
    parameters cannot be sliced in forward.
    """

    @beartype
    def __init__(self, heads: int, dim: int, eps: float):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(heads * dim))
        self.bias = nn.Parameter(torch.zeros(heads * dim))

    def normalize(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        """
        [T, heads*dim!] -> [T, heads*dim!]
        """
        x = x.reshape(-1, heads, self.dim)  # [T heads dim!]
        ms = (x * x).sum(-1, keepdim=True) * (1 / self.dim)  # [T heads 1!]
        x = x * torch.rsqrt(ms + self.eps)  # [T heads dim!]
        return x.reshape(-1, heads * self.dim)  # [T heads*dim!]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [T, heads*dim!] -> [T, heads*dim!]
        """
        return x * self.weight + self.bias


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
    head_dim: int,
    fp32: bool,
    layers: int,
    config: vollo_compiler.Config,
    key_dim: Optional[int] = None,
) -> dict:
    # One group of heads per core when the heads fill the cores evenly, else
    # leave placement to the compiler.
    cores = config.num_cores
    num_heads = (hidden_size if key_dim is None else key_dim) // head_dim
    partitions = cores if num_heads % cores == 0 else None

    input = torch.randn(2, hidden_size)

    model = _Stack().extend(
        RWKV7Attention(
            hidden_size=hidden_size,
            head_dim=head_dim,
            layer_idx=i,
            key_dim=key_dim,
            fp32=fp32,
            head_partitions=partitions,
        )
        for i in range(layers)
    )

    meta = dict(fp32=fp32, hidden_size=hidden_size, head_dim=head_dim, layers=layers)
    if key_dim is not None:
        meta["key_dim"] = key_dim

    return dict(
        model=model,
        x=input,
        time_axis=0,
        # Reading the state is a matmul by an activation.
        allow_dynamic_weights=True,
        meta=meta,
    )


SIZES = [
    dict(hidden_size=192, head_dim=32, fp32=False, layers=1),
    dict(hidden_size=192, head_dim=32, fp32=True, layers=1),
    # ~1M parameters baseline
    dict(hidden_size=512, key_dim=384, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=512, key_dim=384, head_dim=64, fp32=True, layers=1),
    dict(hidden_size=512, key_dim=384, head_dim=64, fp32=False, layers=2),
    dict(hidden_size=512, key_dim=384, head_dim=64, fp32=True, layers=2),
    dict(hidden_size=768, head_dim=64, fp32=False, layers=1),
    dict(hidden_size=768, head_dim=64, fp32=True, layers=1),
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
