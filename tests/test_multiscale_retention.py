import importlib

import numpy as np
import pytest
import torch
import vollo_torch

# A hyphenated file is importable only by name.
MultiScaleRetention = importlib.import_module(
    "vollo_model_zoo.models.multiscale-retention"
).MultiScaleRetention

# Small enough for a quick test: 2 heads of 32 x 64 (FLA's expand_v=2), or 4
# of 16 x 32.
BASE = dict(hidden_size=64, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    # Two key/value heads, so a wrong order of repeated heads shows.
    "gqa": dict(num_heads=4, num_kv_heads=2),
    "expand_k=0.5": dict(expand_k=0.5),
    "expand_v=1": dict(expand_v=1),
    "short_conv": dict(use_short_conv=True),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
    "no_output_gate": dict(use_output_gate=False),
    "sigmoid_gate": dict(gate_fn="sigmoid"),
    "unfused_norm": dict(fuse_norm=False),
    "no_affine": dict(elementwise_affine=False),
}


def _perturb(model: torch.nn.Module) -> None:
    """
    Move every parameter off its initial value: an all-ones norm weight, or a
    zero bias, would hide a wrong mapping.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_multiscale_retention_matches_fla(options: dict):
    from fla.layers.multiscale_retention import (
        MultiScaleRetention as FLAMultiScaleRetention,
    )

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAMultiScaleRetention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = MultiScaleRetention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T <= 64, FLA runs its fp32
    # fused_recurrent kernel; its chunked kernel is only accurate to ~1e-3.
    # T = 32 steps also advances the zoo's RoPE phasor through 32 rotations,
    # against FLA's RoPE at positions 0-31.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(num_kv_heads=2),
        dict(use_short_conv=True, conv_bias=True),
        dict(use_output_gate=False),
    ],
    ids=["default", "gqa", "conv_bias", "no_output_gate"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    The partitioning changes neither the output nor the state dict, which
    loads back into FLA. With GQA, 3 or 6 groups split a key/value head's
    query heads between groups.
    """
    from fla.layers.multiscale_retention import (
        MultiScaleRetention as FLAMultiScaleRetention,
    )

    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    fla = FLAMultiScaleRetention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = MultiScaleRetention(**kwargs, head_partitions=head_partitions)
    zoo = zoo.cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The state dict loads back into FLA.
    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(num_kv_heads=2),
        dict(use_short_conv=True, conv_bias=True),
    ],
)
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = MultiScaleRetention(**kwargs)
    _perturb(unpartitioned)

    partitioned = MultiScaleRetention(**kwargs, head_partitions=head_partitions)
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
    `fp32` must cover the state's decay and update, k's rotation and RoPE's
    phasor. An op that the compiler cannot run in fp32 silently stays bf16,
    so read the precision back from the NNIR (see AGENTS.md, "observing the
    NNIR").
    """
    model = MultiScaleRetention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # Every op producing a group's state [h, dk, dv] (a partitioned line ends
    # in "core(s) p"). BASE has dk != dv, so no other op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    # The state update: the decay, the outer product and their sum.
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates
    # RoPE's rotation of q and k [h, dk] (3 ops each), q . k, and k's scaling
    # by gamma, with q's scale folded into the same constant. k's rotation and
    # scaling feed the update, so take `fp32`; q's feeds only the read, so
    # stays bf16.
    rope = [
        line
        for line in lines
        if "Pointwise" in line and f"- [{h}, {model.head_k_dim}]" in line
    ]
    assert len(rope) == 8 * groups, rope
    k_path = [line for line in rope if "activation_precision: F32" in line]
    assert len(k_path) == (4 * groups if fp32 else 0), rope
    # RoPE's phasor [dk]: its rotation (4 multiplies, an add and a subtract)
    # and its renormalisation (7 ops); and the phasor the step returns.
    phasor = [
        line
        for line in lines
        if "Pointwise" in line
        and "op: Exp" not in line
        and line.split(" - ")[-1].startswith(f"[{model.head_k_dim}]")
    ]
    assert len(phasor) == 13 * groups, phasor
    assert all(precision in line for line in phasor), phasor
    outputs = [
        line
        for line in lines
        if "Output(model_output_index: 2" in line
        or "Output(model_output_index: 3" in line
    ]
    assert len(outputs) == 2 * groups, outputs
    assert all(precision in line for line in outputs), outputs


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        MultiScaleRetention(
            **BASE | dict(hidden_size=96, num_heads=6), head_partitions=head_partitions
        )


def test_num_kv_heads_validation():
    with pytest.raises(ValueError, match="num_kv_heads"):
        MultiScaleRetention(**BASE | dict(num_heads=2, num_kv_heads=3))


def test_head_k_dim_validation():
    # FLA's checks: RotaryEmbedding rotates pairs of lanes (head_k_dim even),
    # and the layer caps head_k_dim at 256.
    with pytest.raises(ValueError, match="head_k_dim"):
        MultiScaleRetention(**BASE | dict(hidden_size=36, num_heads=4))  # 9
    with pytest.raises(ValueError, match="head_k_dim"):
        MultiScaleRetention(**BASE | dict(hidden_size=1024))  # 512


def test_expand_validation():
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = MultiScaleRetention(hidden_size=100, num_heads=1, expand_v=0.07)
    assert model.head_v_dim == 7
    with pytest.raises(ValueError, match="expand_v"):
        MultiScaleRetention(**BASE | dict(expand_v=0.3))  # 64 * 0.3 == 19.2
    with pytest.raises(ValueError, match="expand_k"):
        MultiScaleRetention(**BASE | dict(expand_k=0.3))
