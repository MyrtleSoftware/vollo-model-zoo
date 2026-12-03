import re

import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.mamba1 import Mamba

# Small enough for a quick test. state_size != dt_rank, and intermediate_size
# differs from both, which the NNIR test relies on.
BASE = dict(hidden_size=32, state_size=16, intermediate_size=64, dt_rank=4)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "relu": dict(hidden_act="relu"),
    "use_bias": dict(use_bias=True),
    "no_conv_bias": dict(use_conv_bias=False),
    "conv_kernel=2": dict(conv_kernel=2),
    "dt_rank=auto": dict(dt_rank="auto"),
    "dt_init=constant": dict(dt_init="constant"),
}


def _perturb(model: torch.nn.Module) -> None:
    """
    Move every parameter off its initial value: an all-ones D, or a zero bias,
    would hide a wrong mapping.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_mamba_matches_fla(options: dict):
    from fla.layers.mamba import Mamba as FLAMamba

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAMamba(**kwargs, backend="triton").cuda().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = Mamba(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # Without mamba_ssm installed, FLA runs its fp32 torch recurrence.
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
@pytest.mark.parametrize("use_bias", [False, True])
def test_state_dict_loads_back_into_fla(use_bias: bool):
    """
    The split projections and the transposed A_log are joined and transposed
    back on save, so the state dict is FLA's.
    """
    from fla.layers.mamba import Mamba as FLAMamba

    kwargs = BASE | dict(use_bias=use_bias, use_conv_bias=use_bias)
    torch.manual_seed(0)

    zoo = Mamba(**kwargs)
    _perturb(zoo)

    state_dict = zoo.state_dict()
    fla = FLAMamba(**kwargs, backend="triton")
    fla.load_state_dict(state_dict, strict=True)

    for key, value in fla.state_dict().items():
        torch.testing.assert_close(value, state_dict[key], msg=key)


@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool):
    """
    `fp32` must cover the decay's exp and the state update. An op that the
    compiler cannot run in fp32 silently stays bf16, so read the precision
    back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    model = Mamba(**BASE, fp32=fp32)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    # Every op on one timestep's state [n, d] that runs in fp32: the decay's
    # 1 + expm1(g), the decay multiply, the write B ⊗ (dt u) and their sum.
    # With fp32 the read takes its own bf16 exp.
    shape = f"- [{BASE['state_size']}, {BASE['intermediate_size']}]"
    f32 = [
        line.split("op: ")[1].split(" ")[0]
        for line in lines
        if "Pointwise" in line and shape in line and "F32" in line
    ]
    assert f32 == (["Add", "Mul", "Mul", "Add"] if fp32 else []), f32

    # exp(A_log), a constant, then the step's bf16 exp: the read's with fp32,
    # else the decay's.
    _check_decays(lines, 1, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == 2, exps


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
