import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch

from vollo_model_zoo.models.gsa import GatedSlotAttention

# Small enough for a quick test, with 2-4 heads of 16 x 16 slots x 32.
# expand_k=0.5 keeps the two states' shapes, [h, dk, M] and [h, M, dv],
# apart, which the NNIR test relies on.
BASE = dict(hidden_size=64, num_heads=2, expand_k=0.5)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(num_heads=4),
    "gqa": dict(num_heads=4, num_kv_heads=2),
    "expand_k=1": dict(expand_k=1),
    "expand_v=1.5": dict(expand_v=1.5, elementwise_affine=False),
    "num_slots=12": dict(num_slots=12),
    "feature_map=relu": dict(feature_map="relu"),
    "feature_map=t2r": dict(feature_map="t2r"),
    "t2r_gqa": dict(feature_map="t2r", num_heads=4, num_kv_heads=2),
    "short_conv": dict(use_short_conv=True),
    "short_conv_gqa": dict(use_short_conv=True, num_heads=4, num_kv_heads=2),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
    "no_affine": dict(elementwise_affine=False),
    "gate_logit_normalizer=2": dict(gate_logit_normalizer=2),
    "scale=None": dict(scale=None),
    "scale=0.5": dict(scale=0.5),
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
def test_gsa_matches_fla(options: dict):
    from fla.layers.gsa import GatedSlotAttention as FLAGatedSlotAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAGatedSlotAttention(**kwargs, layer_idx=0).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = GatedSlotAttention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # For T <= 64, FLA runs its fp32 fused_recurrent kernels (one per memory,
    # with an fp32 softmax between them); its chunked kernel is only accurate
    # to ~1e-3.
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
@pytest.mark.parametrize(
    "options",
    [dict(), dict(num_kv_heads=3), dict(num_slots=12), dict(feature_map="t2r")],
)
def test_partitioned_matches_unpartitioned(head_partitions: int, options: dict):
    kwargs = BASE | dict(hidden_size=192, num_heads=6) | options
    torch.manual_seed(0)

    unpartitioned = GatedSlotAttention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = GatedSlotAttention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    # 2e-6: fp32 rounding differs between the two layouts (seen 1.2e-6).
    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=2e-6,
            atol=2e-6,
        )


# Heads of a whole block (dk = M = dv = 32), so that with head_partitions
# each group's feature map runs on a block-aligned slice of a projection.
VM_BASE = dict(hidden_size=128, num_heads=4)

# Every feature map, plus GQA.
VM_OPTIONS = {
    "default": dict(),
    "relu": dict(feature_map="relu"),
    "t2r": dict(feature_map="t2r"),
    "gqa": dict(num_kv_heads=2),
}


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("options", VM_OPTIONS.values(), ids=VM_OPTIONS.keys())
def test_vm_matches_torch(options: dict, head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The FLA test checks the torch model; this checks that it
    compiles to the same thing: the two chained memories, the softmax between
    them, and the feature maps.
    """
    torch.manual_seed(0)
    model = GatedSlotAttention(**VM_BASE | options, head_partitions=head_partitions)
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
    `fp32` must cover a = 1 + e, its transposes and both state updates. An op
    that the compiler cannot run in fp32 silently stays bf16, so read the
    precision back from the NNIR (see AGENTS.md, "observing the NNIR").

    e = a - 1 comes from one bf16 Expm1 per group and no exp feeds the
    updates: Vollo's fp32 exp returns exactly 1 for |g| below
    ~5e-6, which would stop a slow decay's updates.
    """
    model = GatedSlotAttention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)
    h = model.num_heads // groups
    dk, M, dv = model.head_k_dim, model.num_slots, model.head_v_dim

    # Per group: one Expm1, and two bf16 exps, the reads' decay and the
    # softmax's (Vollo's sums have no fp32 form).
    expm1s = [line for line in lines if "op: Expm1" in line]
    assert len(expm1s) == groups, expm1s
    exps = [line for line in lines if "op: Exp {" in line]
    assert len(exps) == 2 * groups, exps
    assert not any("F32" in line for line in exps), exps

    # The decay's transposes (a, or e without fp32), [h, M] -> [h, 1, M] for
    # Hk and [h, M, 1] for Hv,
    # one Concat of M slices each per group.
    for shape in (f"- [{h}, 1, {M}]", f"- [{h}, {M}, 1]"):
        stacks = [line for line in lines if "Concat" in line and shape in line]
        assert len(stacks) == groups, stacks
        assert all(precision in line for line in stacks), stacks

    # Every pointwise op producing a group's states, Hk [h, dk, M] and Hv [h,
    # M, dv] (a partitioned line ends in "core(s) p"): per state, the
    # interpolation's difference, its decay multiply and the sum. BASE has
    # dk == M != dv, so no other op has these shapes.
    for shape in (f"- [{h}, {dk}, {M}]", f"- [{h}, {M}, {dv}]"):
        updates = [line for line in lines if "Pointwise" in line and shape in line]
        assert len(updates) == 3 * groups, updates
        assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        GatedSlotAttention(
            **BASE | dict(hidden_size=192, num_heads=6), head_partitions=head_partitions
        )


def test_num_kv_heads_validation():
    with pytest.raises(ValueError, match="num_kv_heads"):
        GatedSlotAttention(**BASE | dict(num_heads=4, num_kv_heads=3))


def test_num_heads_validation():
    # 64 * 0.5 == 32 key lanes do not split into 3 heads.
    with pytest.raises(ValueError, match="num_heads"):
        GatedSlotAttention(**BASE | dict(num_heads=3))


@pytest.mark.parametrize("expand", ["expand_k", "expand_v"])
def test_expand_validation(expand: str):
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = GatedSlotAttention(
        hidden_size=100, num_heads=1, elementwise_affine=False, **{expand: 0.07}
    )
    assert (model.head_k_dim if expand == "expand_k" else model.head_v_dim) == 7
    with pytest.raises(ValueError, match=expand):
        GatedSlotAttention(**BASE | {expand: 0.3})  # 64 * 0.3 == 19.2


def test_expand_v_needs_no_affine():
    # As FLA: its norm's weight is hidden_size wide, so only the value dim
    # hidden_size fits it.
    with pytest.raises(ValueError, match="expand_v=1"):
        GatedSlotAttention(**BASE | dict(expand_v=2))
    GatedSlotAttention(**BASE | dict(expand_v=2, elementwise_affine=False))
