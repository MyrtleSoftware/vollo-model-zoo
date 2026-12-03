import math
import re

import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch

from vollo_model_zoo.models.mamba2 import Mamba2

# Small enough for a quick test: 12 heads of 8 lanes, so 5 partitions split
# them unevenly. state_size differs from head_dim, which the NNIR test relies
# on.
BASE = dict(hidden_size=48, head_dim=8, state_size=16)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "relu": dict(hidden_act="relu"),
    "no_rmsnorm": dict(rmsnorm=False),
    "relu_no_rmsnorm": dict(hidden_act="relu", rmsnorm=False),
    "norm_before_gate": dict(norm_before_gate=True),
    "use_bias": dict(use_bias=True),
    "no_conv_bias": dict(use_conv_bias=False),
    "conv_kernel=2": dict(conv_kernel=2),
    "D_has_hdim": dict(D_has_hdim=True),
    "dt_limit": dict(dt_limit=(0.01, 0.05)),
    "expand=1": dict(expand=1),
}

# Unpartitioned; one group; uneven groups; one head per group.
PARTITIONS = [(None, True), (1, True), (5, False), (5, True), (12, True)]


def _perturb(model: torch.nn.Module) -> None:
    """
    Move every parameter off its initial value: an all-ones norm weight, or a
    zero bias, would hide a wrong mapping.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))


def _fla(**kwargs) -> torch.nn.Module:
    from fla.layers.mamba2 import Mamba2 as FLAMamba2

    return FLAMamba2(**kwargs, backend="triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_mamba2_matches_fla(options: dict):
    kwargs = BASE | options
    torch.manual_seed(0)

    fla = _fla(**kwargs).cuda().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = Mamba2(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # Without mamba_ssm installed, FLA runs its fp32 torch implementation.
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
@pytest.mark.parametrize("head_partitions, distributed_norm", PARTITIONS)
@pytest.mark.parametrize("use_bias", [False, True])
def test_partitioned_matches_fla(
    head_partitions: int | None, distributed_norm: bool, use_bias: bool
):
    """
    The groups hold their rows of FLA's fused in_proj and conv1d, and their
    share of the norm and out_proj, so FLA's keys are split on load and
    joined back on save, evenly or not.
    """
    kwargs = BASE | dict(use_bias=use_bias, D_has_hdim=use_bias)
    torch.manual_seed(0)

    fla = _fla(**kwargs).cuda().eval()
    _perturb(fla)

    zoo = Mamba2(
        **kwargs, head_partitions=head_partitions, distributed_norm=distributed_norm
    )
    zoo = zoo.cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The joined state dict is FLA's, and loads back into FLA.
    state_dict = zoo.state_dict()
    for key, value in fla.state_dict().items():
        torch.testing.assert_close(state_dict[key], value, rtol=0, atol=0, msg=key)
    _fla(**kwargs).load_state_dict(state_dict, strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions, distributed_norm", PARTITIONS)
def test_partitioned_matches_unpartitioned(
    head_partitions: int | None, distributed_norm: bool
):
    torch.manual_seed(0)

    unpartitioned = Mamba2(**BASE, use_bias=True).eval()
    _perturb(unpartitioned)

    partitioned = Mamba2(
        **BASE,
        use_bias=True,
        head_partitions=head_partitions,
        distributed_norm=distributed_norm,
    ).eval()
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    # The state-dict keys do not depend on the partitioning.
    assert partitioned.state_dict().keys() == unpartitioned.state_dict().keys()

    x = torch.randn(16, BASE["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(), unpartitioned(x).numpy(), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("head_partitions", [None, 2])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None):
    """
    `fp32` must cover the decay's exp, its spread over each head's lanes and
    the state update. An op that the compiler cannot run in fp32 silently
    stays bf16, so read the precision back from the NNIR (see AGENTS.md,
    "observing the NNIR").
    """
    model = Mamba2(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)

    # Per group, exp(A_log), a constant, and the decay: 1 + expm1(g) with fp32,
    # else a bf16 exp(g).
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == (1 if fp32 else 2) * groups, exps

    # The decay spread over each group's lanes for the state, [d]: one Concat
    # of per-head Broadcasts. With fp32 the read takes a bf16 copy.
    d = model.intermediate_size // groups
    spreads = [line for line in lines if "Concat" in line and f"- [{d}]" in line]
    assert sum(precision in line for line in spreads) == groups, spreads

    # Every pointwise op producing a group's state [d, n] (a partitioned line
    # ends in "core(s) p"): the decay multiply, the write w ⊗ B and their sum.
    shape = f"- [{d}, {BASE['state_size']}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates


def test_fp32_keeps_slow_decays_on_vm():
    """
    With decays near 1 (dt A of 1e-3 and 1e-4 a step), the fp32 layer on the
    V80 VM tracks a float64 torch run: the decay reaches the state in fp32,
    not rounded to 1 on the way.
    """
    torch.manual_seed(0)
    model = Mamba2(hidden_size=64, state_size=16, head_dim=32, head_partitions=2)
    with torch.no_grad():
        for group in model.groups:
            group.A_log.copy_(torch.log(torch.tensor([1e-2, 1e-3])))
            group.dt_bias.fill_(math.log(math.expm1(0.1)))  # dt ~ 0.1
            group.in_proj.parts[2].weight.mul_(0.01)

    T = 512
    x = torch.randn(T, 64)
    with torch.no_grad():
        expected = model.double()(x.double()).numpy()
    model.float()

    traced, _ = vollo_torch.fx.prepare_shape(model, x[:2])
    nnir, _ = vollo_torch.fx.nnir.to_nnir(traced).streaming_transform(0)
    program = nnir.to_program(
        vollo_compiler.Config.amd_v80_c6b32(),
        allow_dynamic_weights=True,
        quick_compile=True,
    )
    vm = program.to_vm(bit_accurate=True)
    actual = np.stack([np.asarray(vm.run(x_t.numpy())).reshape(-1) for x_t in x])

    # The last 128 steps: a decay rounded to 1 drifts to about 10% by then.
    a, b = actual[-128:], expected[-128:]
    error = np.sqrt(((a - b) ** 2).mean() / (b**2).mean())
    assert error < 0.02, error


def test_argument_validation():
    # 48 * 2 / 8 = 12 heads.
    with pytest.raises(ValueError, match="divisible by head_dim"):
        Mamba2(hidden_size=48, head_dim=7)
    with pytest.raises(ValueError, match="must equal"):
        Mamba2(**BASE, num_heads=6)
    with pytest.raises(ValueError, match="n_groups"):
        Mamba2(**BASE, n_groups=2)
    for head_partitions in (0, 13):
        with pytest.raises(ValueError, match="head_partitions"):
            Mamba2(**BASE, head_partitions=head_partitions)
    # FLA infers num_heads when it is None or 0.
    assert Mamba2(**BASE, num_heads=0).num_heads == 12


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
