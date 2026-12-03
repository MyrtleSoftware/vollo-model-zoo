import re

import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.rwkv6 import RWKV6Attention

# Small enough for a quick test, with 4 heads of 12 x 24.
BASE = dict(hidden_size=96, num_heads=4, proj_low_rank_dim=8, gate_low_rank_dim=16)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=2": dict(num_heads=2),
    "expand_k=1": dict(expand_k=1.0),
    "expand_v=0.5": dict(expand_v=0.5),
    "low_rank_dims": dict(proj_low_rank_dim=32, gate_low_rank_dim=64),
    "sigmoid_gate": dict(gate_fn="sigmoid"),
    "no_affine": dict(elementwise_affine=False),
    "norm_eps=1e-2": dict(norm_eps=1e-2),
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
# FLA warns on every construction that its RWKV may differ from RWKV-LM's.
@pytest.mark.filterwarnings("ignore:According to Bo")
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_rwkv6_matches_fla(options: dict):
    from fla.layers.rwkv6 import RWKV6Attention as FLARWKV6Attention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLARWKV6Attention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = RWKV6Attention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T <= 64, FLA runs its fp32
    # fused_recurrent kernel; its chunked kernel is only accurate to ~1e-3.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize("options", [dict(), dict(elementwise_affine=False)])
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = RWKV6Attention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = RWKV6Attention(**kwargs, head_partitions=head_partitions)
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
    model = RWKV6Attention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # The log-decay's exp(w), in bf16, then each group's decay: 1 + expm1(g)
    # with fp32, else a bf16 exp(g).
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == (1 if fp32 else 1 + groups), exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the decay multiply, the outer product and
    # their sum. BASE has dk != dv, so no other op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        RWKV6Attention(**BASE | dict(num_heads=6), head_partitions=head_partitions)


def test_num_heads_validation():
    # key_dim = 96 * 0.5 = 48 is not divisible by 5 heads.
    with pytest.raises(ValueError, match="num_heads"):
        RWKV6Attention(**BASE | dict(num_heads=5))


@pytest.mark.parametrize("expand", ["expand_k", "expand_v"])
def test_expand_validation(expand: str):
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    near = dict(hidden_size=100, num_heads=7, expand_k=0.07, expand_v=0.07)
    model = RWKV6Attention(**BASE | near)
    assert (model.head_k_dim, model.head_v_dim) == (1, 1)
    with pytest.raises(ValueError, match=expand):
        RWKV6Attention(**BASE | {expand: 0.3})  # 96 * 0.3 == 28.8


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
