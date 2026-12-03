import importlib
import re

import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch

# A hyphenated file is importable only by name.
YOCOGatedRetention = importlib.import_module(
    "vollo_model_zoo.models.yoco-gated-retention"
).YOCOGatedRetention

# Small enough for a quick test, with 2-4 heads of 32 x 32 or 16 x 16.
BASE = dict(hidden_size=64, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    "rope_theta=500": dict(rope_theta=500.0),
    "rope_inv_freq=yoco": dict(rope_inv_freq="yoco"),
    "gate_logit_normalizer=4": dict(gate_logit_normalizer=4.0),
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
@pytest.mark.parametrize("fuse_norm", [True, False])
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_yoco_gated_retention_matches_fla(options: dict, fuse_norm: bool):
    from fla.layers.yoco import YOCOGatedRetention as FLAYOCOGatedRetention

    kwargs = BASE | options
    torch.manual_seed(0)

    # fuse_norm only chooses FLA's kernel (the norm has no weight to name), so
    # the zoo does not take it; both of FLA's paths must match.
    fla = FLAYOCOGatedRetention(**kwargs, fuse_norm=fuse_norm).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = YOCOGatedRetention(**kwargs).cuda().eval()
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
def test_partitioned_matches_fla(head_partitions: int):
    """
    The q/k/v projections are per group, so FLA's keys are split on load and
    joined back on save.
    """
    from fla.layers.yoco import YOCOGatedRetention as FLAYOCOGatedRetention

    kwargs = BASE | dict(hidden_size=192, num_heads=6)
    torch.manual_seed(0)

    fla = FLAYOCOGatedRetention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = YOCOGatedRetention(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The joined state dict loads back into FLA.
    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


# head_dim decouples the heads from hidden_size: 6 heads of 16 over 64 lanes.
@pytest.mark.parametrize("head_dim", [None, 16], ids=["fla", "head_dim=16"])
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_unpartitioned(head_partitions: int, head_dim: int | None):
    kwargs = BASE | dict(hidden_size=96 if head_dim is None else 64, num_heads=6)
    torch.manual_seed(0)

    unpartitioned = YOCOGatedRetention(**kwargs, head_dim=head_dim)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning, and the joined
    # state dict loads back.
    partitioned = YOCOGatedRetention(
        **kwargs, head_dim=head_dim, head_partitions=head_partitions
    )
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)
    unpartitioned.load_state_dict(partitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


# Heads of a whole block (dk = 32), as linear-attn's VM test: vollo-compiler
# 29.1.0 miscompiled a clamp on a reshape of a Linear's output there, and
# this layer's step swaps lane pairs of a reshape of q_proj's and k_proj's
# outputs.
VM_BASE = dict(hidden_size=128, num_heads=4)

VM_OPTIONS = {
    "default": dict(),
    "bf16": dict(fp32=False),
}


@pytest.mark.parametrize("head_partitions", [None, 2, 4])
@pytest.mark.parametrize("options", VM_OPTIONS.values(), ids=VM_OPTIONS.keys())
def test_vm_matches_torch(options: dict, head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The FLA test checks the torch model; this checks that it
    compiles to the same thing, the pair swap and RoPE's phasor included.
    """
    torch.manual_seed(0)
    model = YOCOGatedRetention(**VM_BASE | options, head_partitions=head_partitions)
    _perturb(model)
    model.eval()

    T = 24
    x = torch.randn(T, VM_BASE["hidden_size"])
    with torch.no_grad():
        expected = model(x).numpy()  # [T, D]

    traced, _ = vollo_torch.fx.prepare_shape(model, x)
    nnir, _ = vollo_torch.fx.nnir.to_nnir(traced).streaming_transform(0)
    program = nnir.to_program(
        vollo_compiler.Config.amd_v80_c6b32(), allow_dynamic_weights=True
    )
    vm = program.to_vm()
    actual = np.stack([np.asarray(vm.run(x[t].numpy())).reshape(-1) for t in range(T)])

    error = np.abs(actual - expected).max() / np.abs(expected).max()
    assert error < 3e-2, error


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None):
    """
    `fp32` must cover exp(g), the state's decay and update, and RoPE's
    phasor. An op that the compiler cannot run in fp32 silently stays bf16,
    so read the precision back from the NNIR (see AGENTS.md, "observing the
    NNIR").
    """
    model = YOCOGatedRetention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)

    # Each group's decay: with fp32, 1 + expm1(g) and a bf16 exp(g) for the
    # read; without, one bf16 exp(g). There is no other Exp.
    _check_decays(lines, groups, fp32)
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == groups, exps

    # Every op producing a group's state [h, dk, dv] (a partitioned line ends
    # in "core(s) p"): the decay, the outer product and their sum. dk == dv
    # here, but no other op has a 3D shape with two head_dim axes.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_dim}, {model.head_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates
    # The transpose of v feeding the outer product, fx's `stack`: per group,
    # one Unsqueeze per value lane and their Concat, built in the update's
    # precision so v converts once.
    transpose = [line for line in lines if "(stack" in line]
    assert len(transpose) == (model.head_dim + 1) * groups, transpose
    assert all(precision in line for line in transpose), transpose
    # RoPE's phasor [dk]: its rotation (4 multiplies, an add and a subtract)
    # and its renormalisation (7 ops); and the phasor the step returns, the
    # step's outputs 2 and 3.
    phasor = [
        line
        for line in lines
        if "Pointwise" in line
        and "op: Exp" not in line
        and line.split(" - ")[-1].startswith(f"[{model.head_dim}]")
    ]
    assert len(phasor) == 13 * groups, phasor
    assert all(precision in line for line in phasor), phasor
    outputs = [
        line
        for line in lines
        if "Output(model_output_index: 2" in line
        or "Output(model_output_index: 3" in line
    ]
    assert len(outputs) == 2 * groups and all(precision in line for line in outputs), (
        outputs
    )


def test_head_dim_shapes():
    # The heads (6 x 64 = 384 lanes) are narrower than hidden_size; gk_proj
    # stays per head.
    model = YOCOGatedRetention(hidden_size=512, num_heads=6, head_dim=64)
    shapes = {name: tuple(p.shape) for name, p in model.state_dict().items()}
    assert shapes == {
        "q_proj.weight": (384, 512),
        "k_proj.weight": (384, 512),
        "v_proj.weight": (384, 512),
        "g_proj.weight": (384, 512),
        "gk_proj.weight": (6, 512),
        "o_proj.weight": (512, 384),
    }
    with torch.no_grad():
        assert model(torch.randn(4, 512)).shape == (4, 512)


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        YOCOGatedRetention(
            **BASE | dict(hidden_size=96, num_heads=6), head_partitions=head_partitions
        )


def test_num_heads_validation():
    with pytest.raises(ValueError, match="num_heads"):
        YOCOGatedRetention(**BASE | dict(num_heads=3))  # 64 % 3 != 0


def test_head_dim_validation():
    # FLA's check: RotaryEmbedding rotates pairs of lanes.
    with pytest.raises(ValueError, match="head_dim"):
        YOCOGatedRetention(**BASE | dict(hidden_size=36, num_heads=4))  # 9


@pytest.mark.parametrize("head_dim", [0, 15])
def test_head_dim_argument_validation(head_dim: int):
    # RoPE rotates pairs of lanes, whatever sets the head width.
    with pytest.raises(ValueError, match="head_dim"):
        YOCOGatedRetention(**BASE, head_dim=head_dim)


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
