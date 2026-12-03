import re

import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.rwkv7 import RWKV7Attention

# Small enough for a quick test, with 4 heads of 16 x 16.
BASE = dict(
    hidden_size=64,
    head_dim=16,
    decay_low_rank_dim=8,
    gate_low_rank_dim=8,
    a_low_rank_dim=8,
    v_low_rank_dim=8,
)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=2": dict(head_dim=None, num_heads=2),
    # Wide enough that FLA's formulas give more than their floor of 32, with
    # head_dim / 64 = 2: decay and a are 64 (32 without the factor), gate 64,
    # v 32 (rounded down from 1.7 * sqrt(128) * 2 = 38).
    "low_rank_defaults": dict(
        hidden_size=128,
        head_dim=128,
        decay_low_rank_dim=None,
        gate_low_rank_dim=None,
        a_low_rank_dim=None,
        v_low_rank_dim=None,
    ),
    "norm_eps": dict(norm_eps=1e-3),
}

# 6 heads of 16 x 16, for partitioning.
SIX_HEADS = dict(hidden_size=96)

# The zoo's key_dim: 6 heads of 16 x 16 in a 64-wide layer.
KEY_DIM = dict(key_dim=96)


def _perturb(model: torch.nn.Module) -> None:
    """
    Move every parameter off its initial value: an all-ones norm weight, or a
    zero bias, would hide a wrong mapping.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.filterwarnings("ignore:According to Bo")
@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_rwkv7_matches_fla(options: dict, layer_idx: int):
    from fla.layers.rwkv7 import RWKV7Attention as FLARWKV7Attention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLARWKV7Attention(**kwargs, layer_idx=layer_idx, num_hidden_layers=2)
    fla = fla.cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = RWKV7Attention(**kwargs, layer_idx=layer_idx).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T < 64, FLA runs its fp32
    # fused_recurrent kernel; its chunked kernel is only accurate to ~1e-3.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")
    # Every layer after the first takes the first layer's values.
    v_first = torch.randn_like(x) if layer_idx else None

    with torch.no_grad():
        expected = fla(x, v_first=v_first)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        v = None if v_first is None else v_first[0]
        actual = zoo.forward_with_v_first(x[0], v)[0].cpu().numpy()  # [T, D]

    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-6, atol=1e-6, err_msg=f"step {t}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.filterwarnings("ignore:According to Bo")
def test_every_layer_of_a_stack_matches_fla():
    """
    Each layer of a stacked FLA RWKV-7 model, built with its `layer_idx`,
    matches the layer as FLA runs it, given the first layer's values, which
    the zoo's first layer returns.
    """
    from fla.models import RWKV7Config, RWKV7Model

    torch.manual_seed(0)
    config = RWKV7Config(num_hidden_layers=3, vocab_size=32, **BASE)
    fla = RWKV7Model(config).cuda().float().eval()
    _perturb(fla)

    # Each layer's input, the first layer's values and the output, as the
    # stack runs it.
    seen = []
    for block in fla.layers:
        block.attn.register_forward_hook(
            lambda _m, _args, kw, out: seen.append(
                (kw["hidden_states"], kw["v_first"], out[0])
            ),
            with_kwargs=True,
        )
    with torch.no_grad():
        fla(torch.randint(0, 32, (1, 32), device="cuda"), use_cache=False)

    v_first = None
    for layer, (x, fla_v_first, expected) in enumerate(seen):
        zoo = RWKV7Attention(**BASE, norm_eps=config.norm_eps, layer_idx=layer)
        zoo = zoo.cuda().eval()
        zoo.load_state_dict(fla.layers[layer].attn.state_dict(), strict=True)
        with torch.no_grad():
            actual, values = zoo.forward_with_v_first(x[0], v_first)
        if layer:
            torch.testing.assert_close(v_first, fla_v_first[0])
        v_first = values
        np.testing.assert_allclose(
            actual.cpu().numpy(),
            expected[0].cpu().numpy(),
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"layer {layer}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.filterwarnings("ignore:According to Bo")
@pytest.mark.parametrize("head_partitions", [2, 3, 6])
def test_partitioned_matches_fla(head_partitions: int):
    from fla.layers.rwkv7 import RWKV7Attention as FLARWKV7Attention

    kwargs = BASE | SIX_HEADS
    torch.manual_seed(0)

    fla = FLARWKV7Attention(**kwargs, layer_idx=0, num_hidden_layers=2)
    fla = fla.cuda().float().eval()
    _perturb(fla)

    zoo = RWKV7Attention(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [SIX_HEADS, KEY_DIM], ids=["six_heads", "key_dim"])
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_unpartitioned(head_partitions: int, shape: dict):
    kwargs = BASE | shape
    torch.manual_seed(0)

    unpartitioned = RWKV7Attention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = RWKV7Attention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None):
    """
    `fp32` must cover exp(w), the decay multiply and the state update. An op
    that the compiler cannot run in fp32 silently stays bf16, so read the
    precision back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    model = RWKV7Attention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # Each group's decay: with fp32, 1 + expm1(w) and a bf16 exp(w) for the
    # read, which only scales the bf16 matmul's operand; without, one bf16
    # exp(w). There is no other Exp.
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == groups, exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the decay multiply and the sum with the
    # erase-and-write matmul. dk == dv here (the port has no value_dim), but
    # no other pointwise op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 2 * groups, updates
    assert all(precision in line for line in updates), updates

    # The erase and the write, one matmul per group, which Vollo runs only in
    # bf16; the fp32 state accumulates it above.
    writes = [line for line in lines if "MatMul" in line and shape in line]
    assert len(writes) == groups, writes


@pytest.mark.parametrize("head_partitions", [0, 4, 12])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        RWKV7Attention(**BASE | SIX_HEADS, head_partitions=head_partitions)


def test_head_dim_validation():
    # As FLA: head_dim takes precedence over num_heads, and must divide hidden_size.
    assert RWKV7Attention(**BASE | dict(num_heads=2)).num_heads == 4
    with pytest.raises(ValueError, match="head_dim"):
        RWKV7Attention(**BASE | dict(head_dim=24))
    with pytest.raises(ValueError, match="num_heads"):
        RWKV7Attention(**BASE | dict(head_dim=None, num_heads=3))
    with pytest.raises(ValueError, match="head_dim or num_heads"):
        RWKV7Attention(**BASE | dict(head_dim=None))


def test_key_dim_shapes():
    # The keys and values are key_dim wide; the token shift and FLA's
    # low-rank dims stay with hidden_size.
    model = RWKV7Attention(**BASE | KEY_DIM)
    D, K = BASE["hidden_size"], KEY_DIM["key_dim"]
    assert model.num_heads == 6
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    r = BASE["decay_low_rank_dim"]  # all three ranks are 8
    assert shapes == {
        **{f"x_{c}": (1, 1, D) for c in "rwkvag"},
        "k_k": (K,),
        "k_a": (K,),
        "r_k": (6, 16),
        **{f"{c}_proj.weight": (K, D) for c in "rkv"},
        "o_proj.weight": (D, K),
        **{f"{c}_lora.lora.0.weight": (r, D) for c in "wag"},
        **{f"{c}_lora.lora.2.weight": (K, r) for c in "wag"},
        **{f"{c}_lora.lora.2.bias": (K,) for c in "wa"},
        "g_norm.weight": (K,),
        "g_norm.bias": (K,),
    }

    # FLA's default ranks follow hidden_size and head_dim, not key_dim.
    ranks = dict(decay_low_rank_dim=None, gate_low_rank_dim=None, a_low_rank_dim=None)
    wide = RWKV7Attention(**BASE | ranks | dict(hidden_size=1024, key_dim=128))
    fla = RWKV7Attention(**BASE | ranks | dict(hidden_size=1024))
    for c in "wag":
        lora = f"{c}_lora.lora.0.weight"
        assert wide.state_dict()[lora].shape == fla.state_dict()[lora].shape


def test_key_dim_validation():
    assert (
        RWKV7Attention(**BASE | dict(key_dim=32, head_dim=None, num_heads=2)).head_dim
        == 16
    )
    with pytest.raises(ValueError, match="key_dim"):
        RWKV7Attention(**BASE | dict(key_dim=40))
    with pytest.raises(ValueError, match="key_dim"):
        RWKV7Attention(**BASE | dict(key_dim=48, head_dim=None, num_heads=5))
    with pytest.raises(ValueError, match="key_dim"):
        RWKV7Attention(**BASE | dict(key_dim=0))


def test_v_first_validation():
    # Every layer after the first takes v_first; the first ignores it, as FLA's.
    x = torch.randn(4, BASE["hidden_size"])
    with pytest.raises(ValueError, match="v_first"):
        RWKV7Attention(**BASE, layer_idx=1)(x)
    first = RWKV7Attention(**BASE)
    y, _ = first.forward_with_v_first(x, torch.randn_like(x))
    torch.testing.assert_close(y, first(x))


def _check_decays(lines: list[str], n: int, fp32: bool) -> None:
    """
    With fp32, each of the n decays is 1 + expm1(g), the Expm1 feeding an F32
    Add, and no Exp is F32: Vollo's fp32 exp returns exactly 1 for |g| below
    ~5.3e-6. Without fp32 there is no Expm1.
    """
    expm1s = [line for line in lines if "op: Expm1" in line]
    assert len(expm1s) == (n if fp32 else 0), expm1s
    for line in expm1s:
        node = re.match(r"Id\((\d+)v", line)[1]
        adds = [
            other
            for other in lines
            if "op: Add { activation_precision: F32 }" in other
            and re.search(rf"inputs: \([^)]*Id\({node}\)", other)
        ]
        assert adds, line
    assert not any("op: Exp {" in line and "F32" in line for line in lines), lines
