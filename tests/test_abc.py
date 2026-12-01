import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch

from vollo_model_zoo.models.abc import ABCAttention

# Small enough for a quick test, with 2 heads of 16 x 32 and 16 slots (FLA's
# expand_k = 0.5, expand_v = 1). FLA's Triton kernel needs head_k_dim and
# num_slots of at least 16.
BASE = dict(hidden_size=64, num_heads=2)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "num_heads=4": dict(hidden_size=128, num_heads=4),
    "expand_k=1": dict(expand_k=1),
    "expand_v=1.5": dict(expand_v=1.5),
    "num_slots=32": dict(num_slots=32),
    "short_conv": dict(use_short_conv=True),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
    "no_rope": dict(use_rope=False),
    "input_gate": dict(use_input_gate=True),
    "no_output_gate": dict(use_output_gate=False),
    "no_norm": dict(use_norm=False),
    "no_norm_no_output_gate": dict(use_norm=False, use_output_gate=False),
    "no_affine": dict(elementwise_affine=False),
    "norm_eps=1e-3": dict(norm_eps=1e-3),
    # Bounds the perturbed logits reach, so the clamp is exercised.
    "clamp=(-0.5, 0.5)": dict(clamp_min=-0.5, clamp_max=0.5),
    "clamp_max_only": dict(clamp_min=None, clamp_max=0.5),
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
def test_abc_matches_fla(options: dict):
    from fla.layers.abc import ABCAttention as FLAABCAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAABCAttention(**kwargs, layer_idx=0).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = ABCAttention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # FLA has only a chunked kernel for ABC; in fp32 at this length it agrees
    # with a per-token reference to ~1e-6. T = 32 steps also turns the zoo's
    # key memory through 32 rotations, against FLA's RoPE at positions 0-31.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


# Unbounded: clamp_min=None keeps the running maximum. Bounded: the widest
# clamp without it, which the logits below saturate.
LARGE_LOGIT_CLAMPS = {
    "unbounded": dict(clamp_min=None, clamp_max=1e4),
    "bounded=64": dict(clamp_min=-64, clamp_max=64),
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize(
    "clamps", LARGE_LOGIT_CLAMPS.values(), ids=LARGE_LOGIT_CLAMPS.keys()
)
def test_large_logits_match_fla(clamps: dict, monkeypatch: pytest.MonkeyPatch):
    """
    Slot logits far beyond exp's range (|s| in the hundreds): unclamped, the
    zoo's running maximum keeps every exp in range; clamped to +-64, the
    step has no maximum, and exp(+-64) must stay in range on its own. FLA's
    chunked kernel is itself inaccurate there (its clamp default keeps it
    away), so the FLA layer runs FLA's naive recurrent reference instead,
    which computes in fp32 with a stable logcumsumexp.
    """
    import fla.layers.abc
    from fla.ops.abc.naive import naive_recurrent_abc

    def naive_abc(q, k, v, s, initial_state=None, output_final_state=False):
        qkvs = (x.transpose(1, 2) for x in (q, k, v, s))  # [B, H, T, _]
        o, _ = naive_recurrent_abc(*qkvs)
        return o.transpose(1, 2).to(q.dtype), None

    monkeypatch.setattr(fla.layers.abc, "chunk_abc", naive_abc)

    kwargs = BASE | clamps
    torch.manual_seed(0)

    fla_layer = fla.layers.abc.ABCAttention(**kwargs, layer_idx=0)
    fla_layer = fla_layer.cuda().float().eval()
    _perturb(fla_layer)
    with torch.no_grad():
        fla_layer.s_proj.weight.mul_(100)

    zoo = ABCAttention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla_layer.state_dict(), strict=True)
    assert zoo.bounded == (clamps["clamp_min"] is not None)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        assert zoo.s_proj(x).abs().max() > 100
        expected = fla_layer(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_unpartitioned(head_partitions: int):
    kwargs = BASE | dict(hidden_size=192, num_heads=6)
    torch.manual_seed(0)

    unpartitioned = ABCAttention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = ABCAttention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


# Heads of a whole block (dk = M = 32): vollo-compiler 29.1.0 miscompiled a
# clamp of a sliced projection only from there (see test_linear_attn.py).
VM_BASE = dict(hidden_size=128, num_heads=2)

VM_OPTIONS = {
    "default": dict(),
    "no_rope": dict(use_rope=False),
    # Bounds the perturbed logits reach, so the clamp is exercised.
    "clamp=(-0.5, 0.5)": dict(clamp_min=-0.5, clamp_max=0.5),
    # Half-open bounds, so the step keeps its running maximum.
    "clamp_max_only": dict(clamp_min=None, clamp_max=0.5),
}


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("options", VM_OPTIONS.values(), ids=VM_OPTIONS.keys())
def test_vm_matches_torch(options: dict, head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The FLA test checks the torch model; this checks that it
    compiles to the same thing: the clamp, the -inf initial maximum (unless
    both bounds are set), the softmax's numerator and sum, and the
    reciprocal of Z.
    """
    torch.manual_seed(0)
    model = ABCAttention(**VM_BASE | options, head_partitions=head_partitions)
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


@pytest.mark.parametrize("bounded", [True, False], ids=["bounded", "unbounded"])
@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None, bounded: bool):
    """
    `fp32` must cover the running maximum (unbounded logits only), the exps
    of the slot logits, k's rotation, the transposes of a, e and k, and the
    memory and normaliser updates; RoPE's phase is fp32 either way. An op
    that the compiler cannot run in fp32 silently stays bf16, so read the
    precision back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    clamps = {} if bounded else dict(clamp_min=None, clamp_max=None)
    # 24 slots, so that dk = 16, M = 24 and dv = 32 tell the shapes apart.
    model = ABCAttention(
        **BASE, num_slots=24, fp32=fp32, head_partitions=head_partitions, **clamps
    )
    assert model.bounded == bounded
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)
    h = model.num_heads // groups
    dk, M, dv = model.head_k_dim, model.num_slots, model.head_v_dim

    # Each group's running maximum and its exps, a and e (bounded: e only).
    # The softmax's numerator, the step's last exp (exp_1 bounded, exp_2
    # not), is outside the fp32 region.
    maxes = [line for line in lines if "op: Max" in line]
    assert len(maxes) == (0 if bounded else groups), maxes
    n_exps = 1 if bounded else 2
    exps = [line for line in lines if "op: Exp" in line]
    numerators = [line for line in exps if f"(exp_{n_exps})" in line]
    assert len(numerators) == groups, exps
    state_exps = [line for line in exps if line not in numerators]
    assert len(state_exps) == n_exps * groups, exps
    assert all(precision in line for line in maxes + state_exps), maxes + state_exps

    # The transposes of a and e (bounded: e only), [h, M, 1], and of k,
    # [h, dk, 1].
    transposes = [
        line for line in lines if "Concat" in line and f"- [{h}, {M}, 1]" in line
    ]
    assert len(transposes) == n_exps * groups, transposes
    k_transposes = [
        line for line in lines if "Concat" in line and f"- [{h}, {dk}, 1]" in line
    ]
    assert len(k_transposes) == groups, k_transposes
    transposes += k_transposes
    assert all(precision in line for line in transposes), transposes

    # k rotated by RoPE, [h, dk]: two multiplies and their sum. q's rotation
    # and q . k have the same shape, and stay bf16 (they feed the reads).
    k_rotation = [
        line
        for line in lines
        if "Pointwise" in line and f"- [{h}, {dk}]" in line and "F32" in line
    ]
    assert len(k_rotation) == (3 * groups if fp32 else 0), k_rotation

    # Every op producing a group's Nk [h, dk, M] (a partitioned line ends in
    # "core(s) p"): the slot decay (unbounded only), the outer product and
    # their sum; and likewise for Nv [h, M, dv].
    nk = f"- [{h}, {dk}, {M}]"
    nk_updates = [line for line in lines if "Pointwise" in line and nk in line]
    assert len(nk_updates) == (2 if bounded else 3) * groups, nk_updates
    nv = f"- [{h}, {M}, {dv}]"
    nv_updates = [line for line in lines if "Pointwise" in line and nv in line]
    assert len(nv_updates) == (2 if bounded else 3) * groups, nv_updates
    updates = nk_updates + nv_updates
    assert all(precision in line for line in updates), updates

    # RoPE's phase, [dk], always F32: its turn (four multiplies, a sum and a
    # difference) and the Newton step (two squares, their sum, a multiply, a
    # difference and two multiplies). The scale on q's phase is bf16.
    phase = [
        line
        for line in lines
        if "Pointwise" in line and f"- [{dk}]" in line and "F32" in line
    ]
    assert len(phase) == 13 * groups, phase

    # The step's states as it returns them: Nk, Nv, Z (and m, unbounded),
    # then RoPE's phase, C and S, [dk].
    states = [
        line
        for line in lines
        if "Output(model_output_index: " in line
        and "Output(model_output_index: 0" not in line
    ]
    assert len(states) == (5 if bounded else 6) * groups, states
    phase_states = [line for line in states if f"- [{dk}]" in line]
    assert len(phase_states) == 2 * groups, states
    assert all("activation_precision: F32" in line for line in phase_states), states
    assert all(precision in line for line in states if line not in phase_states), states


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        ABCAttention(
            **BASE | dict(hidden_size=192, num_heads=6), head_partitions=head_partitions
        )


def test_num_heads_validation():
    # 64 * 0.5 == 32 key lanes do not split into 3 heads.
    with pytest.raises(ValueError, match="num_heads"):
        ABCAttention(**BASE | dict(num_heads=3))


def test_head_k_dim_validation():
    # FLA's checks: RotaryEmbedding rotates pairs of lanes (head_k_dim even),
    # and its kernel caps the head at 256 lanes.
    with pytest.raises(ValueError, match="head_k_dim"):
        ABCAttention(**BASE | dict(hidden_size=36, num_heads=2))  # 9
    with pytest.raises(ValueError, match="head_k_dim"):
        ABCAttention(**BASE | dict(hidden_size=1032, num_heads=2))  # 258
    # Without RoPE, neither applies.
    ABCAttention(**BASE | dict(hidden_size=36, num_heads=2, use_rope=False))


@pytest.mark.parametrize("expand", ["expand_k", "expand_v"])
def test_expand_validation(expand: str):
    # As FLA: 100 * 0.07 == 7.000000000000001 is close enough to an integer.
    model = ABCAttention(hidden_size=100, num_heads=1, use_rope=False, **{expand: 0.07})
    assert (model.head_k_dim if expand == "expand_k" else model.head_v_dim) == 7
    with pytest.raises(ValueError, match=expand):
        ABCAttention(**BASE | {expand: 0.3})  # 64 * 0.3 == 19.2
