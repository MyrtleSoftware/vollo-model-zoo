import re

import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.gla import GatedLinearAttention

# Small enough for a quick test, with 2-4 heads of 16 x 32 (FLA's expand_k =
# 0.5, expand_v = 1).
BASE = dict(hidden_size=64, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    "gqa": dict(num_heads=4, num_kv_heads=2),
    "expand_k=1": dict(expand_k=1),
    "expand_v=1.5": dict(expand_v=1.5),
    "feature_map=relu": dict(feature_map="relu"),
    "feature_map=swish": dict(feature_map="swish"),
    "short_conv": dict(use_short_conv=True),
    "short_conv_gqa": dict(use_short_conv=True, num_heads=4, num_kv_heads=2),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
    "no_output_gate": dict(use_output_gate=False),
    "gate_fn=sigmoid": dict(gate_fn="sigmoid"),
    "gate_fn=silu": dict(gate_fn="silu"),
    "no_fuse_norm": dict(fuse_norm=False),
    "no_affine": dict(elementwise_affine=False),
    "gate_logit_normalizer=3": dict(gate_logit_normalizer=3),
    "gate_low_rank_dim=8": dict(gate_low_rank_dim=8),
    "clamp_min": dict(clamp_min=-0.05),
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
def test_gla_matches_fla(options: dict):
    from fla.layers.gla import GatedLinearAttention as FLAGatedLinearAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAGatedLinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = GatedLinearAttention(**kwargs).cuda().eval()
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
    [
        dict(),
        dict(num_heads=12, num_kv_heads=6),
        dict(
            hidden_size=288,
            num_heads=18,
            num_kv_heads=6,
            use_short_conv=True,
            conv_bias=True,
        ),
    ],
    ids=["default", "gqa", "short_conv_gqa"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    from fla.layers.gla import GatedLinearAttention as FLAGatedLinearAttention

    kwargs = BASE | dict(hidden_size=192, num_heads=6) | options
    torch.manual_seed(0)

    fla = FLAGatedLinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = GatedLinearAttention(**kwargs, head_partitions=head_partitions)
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
        dict(num_heads=12, num_kv_heads=6),
        dict(hidden_size=288, num_heads=18, num_kv_heads=6, use_short_conv=True),
    ],
)
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(hidden_size=192, num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = GatedLinearAttention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = GatedLinearAttention(**kwargs, head_partitions=head_partitions)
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
    model = GatedLinearAttention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # Each group's decay: with fp32, 1 + expm1(g) and a bf16 exp(g) for the
    # read; without, one bf16 exp(g). There is no other Exp.
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == groups, exps

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the decay multiply, the outer product and
    # their sum. BASE has dk != dv, so no other op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates

    # Each group's decay multiply takes its decay from an F32 exp (bf16
    # without fp32), through reshapes only, or with fp32 the Expm1 of
    # 1 + expm1(g): not from the read's bf16 exp.
    # A node is `Id(<n>v<version>)`; its inputs, `Id(<n>)`, are nodes of
    # the same version.
    nodes = {}
    for line in lines:
        if m := re.match(r"Id\((\d+)v(\d+)\)", line):
            nodes[m.groups()] = line

    def exp_source(line: str, version: str) -> str | None:
        for n in re.findall(r"Id\((\d+)\)", line):
            src = nodes.get((n, version), "")
            if "op: Exp" in src:
                return src
            if re.search(r"\) (Reshape|Unsqueeze)\(", src):
                return exp_source(src, version)
            # 1 + expm1(g), not another of the state's own adds.
            if "op: Add { activation_precision: F32 }" in src and shape not in src:
                return exp_source(src, version)
        return None

    decays = [
        source
        for line in updates
        if (source := exp_source(line, re.match(r"Id\(\d+v(\d+)\)", line)[1]))
    ]
    assert len(decays) == groups, updates
    assert all(
        ("op: Expm1" in line) if fp32 else (precision in line) for line in decays
    ), decays


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        GatedLinearAttention(
            **BASE | dict(hidden_size=192, num_heads=6), head_partitions=head_partitions
        )


def test_num_kv_heads_validation():
    with pytest.raises(ValueError, match="num_kv_heads"):
        GatedLinearAttention(**BASE | dict(num_heads=4, num_kv_heads=3))


def test_num_heads_validation():
    # 64 * 0.5 == 32 key lanes do not split into 3 heads.
    with pytest.raises(ValueError, match="num_heads"):
        GatedLinearAttention(**BASE | dict(num_heads=3))


@pytest.mark.parametrize("expand", ["expand_k", "expand_v"])
def test_expand_validation(expand: str):
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = GatedLinearAttention(hidden_size=100, num_heads=1, **{expand: 0.07})
    assert (model.head_k_dim if expand == "expand_k" else model.head_v_dim) == 7
    with pytest.raises(ValueError, match=expand):
        GatedLinearAttention(**BASE | {expand: 0.3})  # 64 * 0.3 == 19.2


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
