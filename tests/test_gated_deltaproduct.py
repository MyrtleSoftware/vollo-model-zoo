import importlib
import re

import numpy as np
import pytest
import torch
import vollo_torch

# A hyphenated file is importable only by name.
GatedDeltaProduct = importlib.import_module(
    "vollo_model_zoo.models.gated-deltaproduct"
).GatedDeltaProduct

# Small enough for a quick test, with 2-4 heads of 16 x 32.
BASE = dict(hidden_size=64, head_dim=16, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    "gva": dict(num_v_heads=4),
    "expand_v=1.5": dict(expand_v=1.5),
    "conv_size=3": dict(conv_size=3),
    "no_output_gate": dict(use_output_gate=False),
    "no_forget_gate": dict(use_forget_gate=False),
    "no_neg_eigval": dict(allow_neg_eigval=False),
    "conv_bias": dict(conv_bias=True),
    "num_householder=1": dict(num_householder=1),
    "num_householder=3": dict(num_householder=3),
    "gva_num_householder=3": dict(num_v_heads=4, num_householder=3),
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
def test_gated_deltaproduct_matches_fla(options: dict):
    from fla.layers.gated_deltaproduct import GatedDeltaProduct as FLAGatedDeltaProduct

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAGatedDeltaProduct(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = GatedDeltaProduct(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T <= 64, FLA runs its fp32
    # fused_recurrent kernel (gated_delta_rule's, over n sub-steps per
    # token). With gradients it runs the chunked kernel, which rejects fp32.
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
        dict(num_v_heads=12),
        dict(conv_bias=True),
        dict(num_v_heads=12, num_householder=3),
    ],
    ids=["default", "gva", "conv_bias", "gva_num_householder=3"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    The q/k/v and output-gate projections and the convolutions are per group,
    so FLA's keys are split on load and joined back on save. k and v hold the
    n sub-steps side by side, so a group's rows are taken from each sub-step.
    """
    from fla.layers.gated_deltaproduct import GatedDeltaProduct as FLAGatedDeltaProduct

    kwargs = BASE | dict(num_heads=6) | options
    torch.manual_seed(0)

    fla = FLAGatedDeltaProduct(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = GatedDeltaProduct(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The joined state dict loads back into FLA.
    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize("options", [dict(), dict(num_v_heads=12)])
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = GatedDeltaProduct(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = GatedDeltaProduct(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("use_forget_gate", [True, False])
@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(
    fp32: bool, head_partitions: int | None, use_forget_gate: bool
):
    """
    `fp32` must cover exp(g), the decay multiply and the state update. An op
    that the compiler cannot run in fp32 silently stays bf16, so read the
    precision back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    model = GatedDeltaProduct(
        **BASE,
        use_forget_gate=use_forget_gate,
        fp32=fp32,
        head_partitions=head_partitions,
    )
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)
    decays = groups if use_forget_gate else 0

    # exp(A_log), a constant, then each group's decay: 1 + expm1(g) with fp32,
    # else a bf16 exp(g). Without the forget gate there is neither.
    _check_decays(lines, decays, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == ((1 if fp32 else 1 + decays) if use_forget_gate else 0), exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the decay multiply, if gated, then the sum
    # of the state and its update. BASE has dk != dv, so no other op has this
    # shape.
    h = model.num_v_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == decays + groups, updates
    assert all(precision in line for line in updates), updates

    # The update itself, all n sub-steps' outer products, is one matmul per
    # group, which has no fp32.
    outers = [line for line in lines if "MatMul" in line and shape in line]
    assert len(outers) == groups, outers


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        GatedDeltaProduct(**BASE | dict(num_heads=6), head_partitions=head_partitions)


def test_num_v_heads_validation():
    with pytest.raises(ValueError, match="num_v_heads"):
        GatedDeltaProduct(**BASE | dict(num_heads=4, num_v_heads=6))


def test_num_householder_validation():
    with pytest.raises(ValueError, match="num_householder"):
        GatedDeltaProduct(**BASE | dict(num_householder=0))


def test_expand_v_validation():
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    assert GatedDeltaProduct(**BASE | dict(head_dim=100, expand_v=0.07)).head_v_dim == 7
    with pytest.raises(ValueError, match="expand_v"):
        GatedDeltaProduct(**BASE | dict(expand_v=0.3))  # 16 * 0.3 == 4.8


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
