import importlib

import numpy as np
import pytest
import torch
import vollo_torch

# A hyphenated file is importable only by name.
DeltaNet = importlib.import_module("vollo_model_zoo.models.delta-net").DeltaNet

# Small enough for a quick test, with 4 heads of 16 x 16.
BASE = dict(hidden_size=64, num_heads=4)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=2": dict(num_heads=2),
    "expand_k=0.5": dict(expand_k=0.5),
    "expand_v=2": dict(expand_v=2),
    "conv_size=3": dict(conv_size=3),
    "conv_bias": dict(conv_bias=True),
    "gate": dict(use_gate=True),
    "neg_eigval": dict(allow_neg_eigval=True),
    "no_beta": dict(use_beta=False),
    "no_beta_neg_eigval": dict(use_beta=False, allow_neg_eigval=True),
    "relu": dict(qk_activation="relu"),
    "elu": dict(qk_activation="elu"),
    "identity": dict(qk_activation="identity"),
    "sum_norm": dict(qk_norm="sum"),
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
def test_delta_net_matches_fla(options: dict):
    from fla.layers.delta_net import DeltaNet as FLADeltaNet

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLADeltaNet(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = DeltaNet(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # For T <= 64, FLA runs its fp32 fused_recurrent kernel; its chunked
    # kernel is only accurate to ~1e-3.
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
    [dict(), dict(conv_bias=True), dict(expand_v=2, qk_activation="relu")],
    ids=["default", "conv_bias", "expand_v=2_relu"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    The q/k/v projections and convolutions are per group, so FLA's keys are
    split on load and joined back on save, over one group or several.
    """
    from fla.layers.delta_net import DeltaNet as FLADeltaNet

    # 6 heads of 16 x 16.
    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    fla = FLADeltaNet(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = DeltaNet(**kwargs, head_partitions=head_partitions).cuda().eval()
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
@pytest.mark.parametrize("options", [dict(), dict(use_gate=True, use_beta=False)])
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    # 6 heads of 16 x 16.
    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = DeltaNet(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = DeltaNet(**kwargs, head_partitions=head_partitions)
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
    `fp32` must cover the state update. An op that the compiler cannot run in
    fp32 silently stays bf16, so read the precision back from the NNIR (see
    AGENTS.md, "observing the NNIR").
    """
    # expand_v=2 makes dk != dv, so the state's shape is unique.
    kwargs = BASE | dict(expand_v=2)
    model = DeltaNet(**kwargs, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, kwargs["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)

    # No decay, so no exp anywhere.
    exps = [line for line in lines if "op: Exp" in line]
    assert len(exps) == 0, exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the outer product and the sum.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 2 * groups, updates
    assert all(precision in line for line in updates), updates

    # w's transpose for the outer product, [h, 1, dv], is built in the same
    # precision as the update: in fp32, w is converted once and then sliced.
    shape = f"- [{h}, 1, {model.head_v_dim}]"
    transposes = [line for line in lines if "Concat" in line and shape in line]
    assert len(transposes) == groups, transposes
    assert all(precision in line for line in transposes), transposes


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        DeltaNet(
            **BASE | dict(hidden_size=96, num_heads=6), head_partitions=head_partitions
        )


def test_num_heads_validation():
    with pytest.raises(ValueError, match="num_heads"):
        DeltaNet(**BASE | dict(num_heads=6))  # 64 / 6


def test_expand_validation():
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = DeltaNet(hidden_size=100, expand_k=0.07, expand_v=0.07, num_heads=7)
    assert (model.head_k_dim, model.head_v_dim) == (1, 1)
    with pytest.raises(ValueError, match="expand_k"):
        DeltaNet(**BASE | dict(expand_k=0.3))  # 64 * 0.3 == 19.2
    with pytest.raises(ValueError, match="expand_v"):
        DeltaNet(**BASE | dict(expand_v=0.3))
