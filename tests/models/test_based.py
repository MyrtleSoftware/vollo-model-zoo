import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch
from beartype.roar import BeartypeCallHintParamViolation

from vollo_model_zoo.models.based import BasedLinearAttention

# Small enough for a quick test, with 4 heads of 8 x 16, so F = 1 + 8 + 36 = 45
# feature-mapped key lanes; F != dv, which the NNIR test relies on.
BASE = dict(hidden_size=64, num_heads=4, num_key_value_heads=4, feature_dim=8)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "feature_dim=16": dict(feature_dim=16),
    "feature_dim=1": dict(feature_dim=1),
    "num_heads=2": dict(num_heads=2, num_key_value_heads=2),
    # head_v_dim = 66 // 4 = 16: o_proj maps 64 lanes back to 66.
    "hidden_size=66": dict(hidden_size=66),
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
def test_based_matches_fla(options: dict):
    from fla.layers.based import BasedLinearAttention as FLABasedLinearAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLABasedLinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = BasedLinearAttention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # FLA's default mode, "parallel", runs one fp32 kernel (allow_tf32=False)
    # at any T, in place of the fused_recurrent kernel the other ports
    # compare against. It works in 128-step query chunks (BTL), so T = 160
    # also covers keys from an earlier chunk and a partial last chunk.
    T = 160
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_fla(head_partitions: int):
    from fla.layers.based import BasedLinearAttention as FLABasedLinearAttention

    kwargs = BASE | dict(hidden_size=96, num_heads=6, num_key_value_heads=6)
    torch.manual_seed(0)

    fla = FLABasedLinearAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = BasedLinearAttention(**kwargs, head_partitions=head_partitions)
    zoo = zoo.cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_unpartitioned(head_partitions: int):
    kwargs = BASE | dict(hidden_size=96, num_heads=6, num_key_value_heads=6)
    torch.manual_seed(0)

    unpartitioned = BasedLinearAttention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = BasedLinearAttention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


# Heads of whole blocks (d = 32, dv = 32), as well as FLA's d = 16: the feature
# map's constant Linears are block-diagonal over the heads, so the head width
# sets where their blocks fall, and d = 32 also takes dim**-0.25 off a power
# of two.
VM_BASE = dict(hidden_size=128, num_heads=4, num_key_value_heads=4)

VM_OPTIONS = {
    "default": dict(),
    "feature_dim=32": dict(feature_dim=32),
}


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("options", VM_OPTIONS.values(), ids=VM_OPTIONS.keys())
def test_vm_matches_torch(options: dict, head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The FLA test checks the torch model; this checks that it
    compiles to the same thing.
    """
    torch.manual_seed(0)
    model = BasedLinearAttention(**VM_BASE | options, head_partitions=head_partitions)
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
    `fp32` must cover the state updates. An op that the compiler cannot run in
    fp32 silently stays bf16, so read the precision back from the NNIR (see
    AGENTS.md, "observing the NNIR").
    """
    model = BasedLinearAttention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    H, F, dv = model.num_heads, model.feature_size, model.head_v_dim

    # Every pointwise op producing a head's state S [F, dv] (each head has its
    # own Scan; a partitioned line ends in "core(s) p"): the outer product and
    # the sum. BASE has F != dv, so no other op has this shape.
    shape = f"- [{F}, {dv}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 2 * H, updates
    assert all(precision in line for line in updates), updates

    # And the sum producing z [F]. The products q * k and q * z share the
    # shape but feed bf16-only sums, so they stay bf16.
    shape = f"- [{F}]"
    updates = [line for line in lines if "op: Add" in line and shape in line]
    assert len(updates) == H, updates
    assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        BasedLinearAttention(
            **BASE | dict(hidden_size=96, num_heads=6, num_key_value_heads=6),
            head_partitions=head_partitions,
        )


def test_num_key_value_heads_validation():
    with pytest.raises(ValueError, match="num_key_value_heads"):
        BasedLinearAttention(**BASE | dict(num_key_value_heads=2))


@pytest.mark.parametrize(
    "options",
    [dict(feature_dim=0), dict(hidden_size=3)],
    ids=["feature_dim=0", "hidden_size<num_heads"],
)
def test_sizes_validation(options: dict):
    with pytest.raises(ValueError, match="num_heads"):
        BasedLinearAttention(**BASE | options)


@pytest.mark.parametrize(
    "options",
    [dict(causal=False), dict(feature_name="t2r")],
    ids=["causal=False", "feature_name"],
)
def test_unported_options_rejected(options: dict):
    with pytest.raises(BeartypeCallHintParamViolation):
        BasedLinearAttention(**BASE | options)
