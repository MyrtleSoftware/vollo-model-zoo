import importlib

import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch
from beartype.roar import BeartypeCallHintParamViolation

# A hyphenated file is importable only by name.
LinearAttention = importlib.import_module(
    "vollo_model_zoo.models.linear-attn"
).LinearAttention

# Small enough for a quick test, with 4 heads of 16 x 32 (2 of 32 x 64).
# expand_v=2 keeps dk != dv, which the NNIR test relies on.
BASE = dict(hidden_size=64, num_heads=4, expand_v=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=2": dict(num_heads=2),
    "gqa": dict(num_kv_heads=2),
    "expand_k=0.5": dict(expand_k=0.5),
    "expand_v=1": dict(expand_v=1),
    "t2r": dict(feature_map="t2r"),
    "elu": dict(feature_map="elu"),
    "relu": dict(feature_map="relu"),
    "identity": dict(feature_map="identity"),
    "tie_feature_map_qk": dict(tie_feature_map_qk=True),
    "no_output_norm": dict(output_norm="identity"),
    # One flag at a time, so a swap of q and k is caught. elu keeps the sums
    # positive.
    "norm_q": dict(feature_map="elu", norm_q=True),
    "norm_k": dict(feature_map="elu", norm_k=True),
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
def test_linear_attn_matches_fla(options: dict):
    from fla.layers.linear_attn import LinearAttention as FLALinearAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLALinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = LinearAttention(**kwargs).cuda().eval()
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(num_heads=12, num_kv_heads=6),
        dict(hidden_size=144, num_heads=18, num_kv_heads=6),
        dict(feature_map="elu"),
    ],
    ids=["default", "gqa", "gqa3", "elu"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    The partitioning changes neither the result nor the state dict, which
    loads back into FLA.
    """
    from fla.layers.linear_attn import LinearAttention as FLALinearAttention

    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    fla = FLALinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = LinearAttention(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize("options", [dict(), dict(num_heads=12, num_kv_heads=6)])
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(hidden_size=96, num_heads=6) | options
    torch.manual_seed(0)

    # In float64: in float32, the groups' narrower matmuls round differently.
    unpartitioned = LinearAttention(**kwargs).double()
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = LinearAttention(**kwargs, head_partitions=head_partitions)
    partitioned.double().load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"], dtype=torch.float64)

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


# Heads of a whole block (dk = 32), so that each group's q and k are
# block-aligned slices of the wide projections.
VM_BASE = dict(hidden_size=128, num_heads=4, expand_v=2)

# Every feature map, plus the norms and GQA.
VM_OPTIONS = {
    "default": dict(),
    "t2r": dict(feature_map="t2r"),
    "elu": dict(feature_map="elu"),
    "relu": dict(feature_map="relu"),
    "identity": dict(feature_map="identity"),
    "relu_norm_qk": dict(feature_map="relu", norm_q=True, norm_k=True),
    "gqa": dict(hidden_size=256, num_heads=8, num_kv_heads=4),
}


# Partitions whose per-group q and k are one block wide on c6b32 (4: one
# 32-lane head per core) and on c3b64 (2: two heads per core): relu and elu
# then clamp a block-aligned slice of a wide projection, a case
# vollo-compiler 29.1.0 miscompiled by dropping the clamp.
VM_CONFIGS = {
    "V80": (vollo_compiler.Config.amd_v80_c6b32, [None, 2, 4]),
    "IA-840f": (vollo_compiler.Config.bittware_ia840f_c3b64, [2]),
}


@pytest.mark.parametrize(
    "config, head_partitions",
    [(c, p) for c, (_, parts) in VM_CONFIGS.items() for p in parts],
)
@pytest.mark.parametrize("options", VM_OPTIONS.values(), ids=VM_OPTIONS.keys())
def test_vm_matches_torch(options: dict, config: str, head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The FLA test checks the torch model; this checks that it
    compiles to the same thing.
    """
    kwargs = VM_BASE | options
    torch.manual_seed(0)
    # The same weights whatever the partitioning.
    unpartitioned = LinearAttention(**kwargs)
    _perturb(unpartitioned)
    model = LinearAttention(**kwargs, head_partitions=head_partitions)
    model.load_state_dict(unpartitioned.state_dict(), strict=True)
    model.eval()

    T = 24
    x = torch.randn(T, kwargs["hidden_size"])
    with torch.no_grad():
        expected = model(x).numpy()  # [T, D]

    traced, _ = vollo_torch.fx.prepare_shape(model, x)
    nnir, _ = vollo_torch.fx.nnir.to_nnir(traced).streaming_transform(0)
    program = nnir.to_program(VM_CONFIGS[config][0](), allow_dynamic_weights=True)
    vm = program.to_vm()
    actual = np.stack([np.asarray(vm.run(x[t].numpy())).reshape(-1) for t in range(T)])

    error = np.abs(actual - expected).max() / np.abs(expected).max()
    assert error < 3e-2, error


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None):
    """
    `fp32` must cover the state update. An op that the compiler cannot run in
    fp32 silently stays bf16, so read the precision back from the NNIR (see
    AGENTS.md, "observing the NNIR").
    """
    model = LinearAttention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): the outer product and the sum. BASE has
    # dk != dv, so no other op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_k_dim}, {model.head_v_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 2 * groups, updates
    assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        LinearAttention(
            **BASE | dict(hidden_size=96, num_heads=6), head_partitions=head_partitions
        )


def test_num_kv_heads_validation():
    with pytest.raises(ValueError, match="num_kv_heads"):
        LinearAttention(**BASE | dict(num_kv_heads=3))


def test_num_heads_validation():
    with pytest.raises(ValueError, match="num_heads"):
        LinearAttention(**BASE | dict(num_heads=3))  # 64 / 3 is not an integer


@pytest.mark.parametrize("expand", ["expand_k", "expand_v"])
def test_expand_validation(expand: str):
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = LinearAttention(**BASE | {"hidden_size": 100, "num_heads": 1, expand: 0.07})
    assert (model.head_k_dim if expand == "expand_k" else model.head_v_dim) == 7
    with pytest.raises(ValueError, match=expand):
        LinearAttention(**BASE | {expand: 0.3})  # 64 * 0.3 == 19.2


@pytest.mark.parametrize(
    "options",
    [
        dict(feature_map="hedgehog"),
        dict(feature_map="dpfp"),
        dict(do_feature_map_norm=True),
    ],
    ids=["hedgehog", "dpfp", "do_feature_map_norm"],
)
def test_unported_options_rejected(options: dict):
    with pytest.raises(BeartypeCallHintParamViolation):
        LinearAttention(**BASE | options)
