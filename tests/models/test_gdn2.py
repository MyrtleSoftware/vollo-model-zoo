import re

import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.gdn2 import GatedDeltaNet2

# Small enough for a quick test, with 2-4 heads of 16 x 16.
BASE = dict(hidden_size=64, head_dim=16, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    "gva": dict(num_v_heads=4),
    "expand_v=1.5": dict(expand_v=1.5),
    "conv_size=3": dict(conv_size=3),
    "neg_eigval": dict(allow_neg_eigval=True),
    "conv_bias": dict(conv_bias=True),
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
def test_gdn2_matches_fla(options: dict):
    from fla.layers.gdn2 import GatedDeltaNet2 as FLAGatedDeltaNet2

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAGatedDeltaNet2(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = GatedDeltaNet2(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T <= 64, FLA runs its fp32
    # fused_recurrent kernel; its chunked kernel is only accurate to ~1e-3.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    # FLA's GDN-2 computes its gate in torch (no PTX softplus, which
    # gated-deltanet needs 2e-5 for), so 1e-5 holds.
    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize(
    "options",
    [dict(), dict(num_v_heads=12), dict(conv_bias=True)],
    ids=["default", "gva", "conv_bias"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    Partitioned, the q/k/v projections and convolutions are per group, so
    FLA's keys are split on load and joined back on save.
    """
    from fla.layers.gdn2 import GatedDeltaNet2 as FLAGatedDeltaNet2

    kwargs = BASE | dict(num_heads=6) | options
    torch.manual_seed(0)

    fla = FLAGatedDeltaNet2(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = GatedDeltaNet2(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The joined state dict loads back into FLA, once A_log is per head again.
    state = zoo.state_dict()
    state["A_log"] = state["A_log"][:: zoo.head_k_dim]
    fla.load_state_dict(state, strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_A_log_loads_per_head_or_per_lane():
    """
    FLA's A_log is per query/key head (not per value head); the zoo's is per
    key lane. Both load, to the same layer.
    """
    torch.manual_seed(0)
    model = GatedDeltaNet2(**BASE | dict(num_v_heads=4))
    state = model.state_dict()
    A_log = torch.randn(2)
    state["A_log"] = A_log

    model.load_state_dict(state, strict=True)
    np.testing.assert_array_equal(
        model.A_log.detach().numpy(), A_log.repeat_interleave(16).numpy()
    )

    other = GatedDeltaNet2(**BASE | dict(num_v_heads=4))
    other.load_state_dict(model.state_dict(), strict=True)
    np.testing.assert_array_equal(
        other.A_log.detach().numpy(), model.A_log.detach().numpy()
    )


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize("options", [dict(), dict(num_v_heads=12)])
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = GatedDeltaNet2(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = GatedDeltaNet2(**kwargs, head_partitions=head_partitions)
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
    `fp32` must cover exp(g), the decay multiply and the state update. An op
    that the compiler cannot run in fp32 silently stays bf16, so read the
    precision back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    # expand_v=2 makes dk != dv, so the state's shape is unique.
    kwargs = BASE | dict(expand_v=2)
    model = GatedDeltaNet2(**kwargs, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, kwargs["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)

    # exp(A_log), a constant, then each group's decay: 1 + expm1(g) with fp32,
    # else a bf16 exp(g).
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == (1 if fp32 else 1 + groups), exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the decay multiply, the outer product and
    # their sum. With dk != dv, no other op has this shape.
    h = model.num_v_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        GatedDeltaNet2(**BASE | dict(num_heads=6), head_partitions=head_partitions)


def test_num_v_heads_validation():
    with pytest.raises(ValueError, match="num_v_heads"):
        GatedDeltaNet2(**BASE | dict(num_heads=4, num_v_heads=6))


def test_expand_v_validation():
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    assert GatedDeltaNet2(**BASE | dict(head_dim=100, expand_v=0.07)).head_v_dim == 7
    with pytest.raises(ValueError, match="expand_v"):
        GatedDeltaNet2(**BASE | dict(expand_v=0.3))  # 16 * 0.3 == 4.8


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
