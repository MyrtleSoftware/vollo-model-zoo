import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.hgrn2 import HGRN2Attention

# Small enough for a quick test, with 2 heads of 24 x 32 (expand_ratio does
# not divide hidden_size, so head_f_dim != head_i_dim).
BASE = dict(hidden_size=64, expand_ratio=24)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "expand_ratio=16": dict(expand_ratio=16),
    "num_heads=4": dict(num_heads=4, expand_ratio=None),
    "short_conv": dict(use_short_conv=True),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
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
def test_hgrn2_matches_fla(options: dict):
    from fla.layers.hgrn2 import HGRN2Attention as FLAHGRN2Attention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAHGRN2Attention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = HGRN2Attention(**kwargs).cuda().eval()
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
    [dict(), dict(expand_ratio=14), dict(use_short_conv=True)]
    + [dict(use_short_conv=True, conv_bias=True)],
    ids=["default", "expand_ratio=14", "short_conv", "conv_bias"],
)
def test_partitioned_matches_fla(head_partitions: int, options: dict):
    """
    Partitioned, the q/f/i projections and convolutions are per group, so
    FLA's keys are split on load and joined back on save.
    """
    from fla.layers.hgrn2 import HGRN2Attention as FLAHGRN2Attention

    # 6 heads of 16 x 16, or of 14 x 16 (head_f_dim != head_i_dim).
    kwargs = BASE | dict(hidden_size=96, expand_ratio=16) | options
    torch.manual_seed(0)

    fla = FLAHGRN2Attention(**kwargs).cuda().float().eval()
    _perturb(fla)

    zoo = HGRN2Attention(**kwargs, head_partitions=head_partitions).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # The joined state dict loads back into FLA.
    fla.load_state_dict(zoo.state_dict(), strict=True)

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"], device="cuda")

    with torch.no_grad():
        expected = fla(x)[0][0].cpu().numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).cpu().numpy()  # [T, D]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("head_partitions", [None, 2])
def test_every_layer_of_a_stack_matches_fla(head_partitions: int | None):
    """
    Each layer of a stacked FLA HGRN2 model, given the lower bound the
    docstring computes from the model's `lower_bounds`, matches the layer as
    FLA runs it; partitioned, each group takes its rows of the bound.
    """
    from fla.models import HGRN2Config, HGRN2Model

    torch.manual_seed(0)
    kwargs = dict(hidden_size=64, expand_ratio=32)  # forget gates hidden_size wide
    config = HGRN2Config(num_hidden_layers=3, vocab_size=32, **kwargs)
    fla = HGRN2Model(config).cuda().float().eval()
    _perturb(fla)

    # Each layer's input, lower bound and output, as the stack runs it.
    seen = []
    for block in fla.layers:
        block.attn.register_forward_hook(
            lambda _m, _args, kw, out: seen.append(
                (kw["hidden_states"], kw["lower_bound"], out[0])
            ),
            with_kwargs=True,
        )
    with torch.no_grad():
        fla(torch.randint(0, 32, (1, 32), device="cuda"), use_cache=False)

    lb = fla.lower_bounds.softmax(0)
    bounds = lb.cumsum(0) - lb[0]
    for layer, (x, bound, expected) in enumerate(seen):
        torch.testing.assert_close(bounds[layer], bound)
        zoo = HGRN2Attention(
            **kwargs, head_partitions=head_partitions, lower_bound=bounds[layer]
        )
        zoo = zoo.cuda().eval()
        zoo.load_state_dict(fla.layers[layer].attn.state_dict(), strict=True)
        with torch.no_grad():
            actual = zoo(x[0])
        np.testing.assert_allclose(
            actual.cpu().numpy(),
            expected[0].cpu().numpy(),
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"layer {layer}",
        )


# 6 heads: FLA's 16 x 16, and head_dim's 24 x 24 on a 40-wide layer.
@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hidden_size=96, expand_ratio=16),
        dict(hidden_size=40, num_heads=6, expand_ratio=None, head_dim=24),
    ],
    ids=["fla", "head_dim"],
)
def test_partitioned_matches_unpartitioned(head_partitions: int, kwargs: dict):
    torch.manual_seed(0)

    unpartitioned = HGRN2Attention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = HGRN2Attention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)
    state = partitioned.state_dict()
    assert state.keys() == unpartitioned.state_dict().keys()
    for key, tensor in unpartitioned.state_dict().items():
        assert torch.equal(state[key], tensor), key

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
    model = HGRN2Attention(**BASE, fp32=fp32, head_partitions=head_partitions)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.groups)

    # The decay is never formed (the update takes k = 1 - decay), so no exp
    # can round a decay near 1 to 1.
    assert not [line for line in lines if "op: Exp" in line]

    # Every pointwise op producing a group's state [h, dk, dv] (a partitioned
    # line ends in "core(s) p"): v^T - S, its product with k, and the sum
    # with S. BASE has dk != dv, so no other op has this shape.
    h, dk, dv = model.groups[0].num_heads, model.head_f_dim, model.head_i_dim
    shape = f"- [{h}, {dk}, {dv}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates


def test_fp32_keeps_slow_decays_on_vm():
    """
    With decays near 1 (f around 9, so k = 1 - decay ~ 1e-4), the fp32 state
    update on the V80 VM tracks a float64 torch run more closely than bf16.
    """
    from vollo_model_zoo import vm

    errors = {}
    for fp32 in (False, True):
        torch.manual_seed(0)
        model = HGRN2Attention(hidden_size=64, expand_ratio=32, fp32=fp32).eval()
        _perturb(model)
        with torch.no_grad():
            model.groups[0].f_proj.weight[:, 0] = 9 / 4  # f ~ 9 from x[:, 0] = 4
            model.groups[0].f_proj.weight[:, 1:] *= 0.3
        ref = HGRN2Attention(hidden_size=64, expand_ratio=32).double().eval()
        ref.load_state_dict(model.state_dict(), strict=True)

        x = torch.randn(256, 64)
        x[:, 0] = 4
        with torch.no_grad():
            expected = ref(x.double()).numpy()[128:]
        program = vm._vollo_compile(
            model,
            x[:2],
            time_axis=0,
            config=vm.CONFIGS["V80"],
            allow_dynamic_weights=True,
        )
        sim = program.to_vm()
        actual = np.stack([np.asarray(sim.run(x[t].numpy())) for t in range(256)])
        actual = actual.reshape(256, -1)[128:]
        errors[fp32] = np.sqrt(((actual - expected) ** 2).mean() / (expected**2).mean())

    assert errors[True] < 0.01, errors
    assert errors[True] < errors[False], errors


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        HGRN2Attention(hidden_size=96, expand_ratio=16, head_partitions=head_partitions)


def test_num_heads_validation():
    # As FLA: expand_ratio, when given, sets num_heads; otherwise num_heads
    # must divide hidden_size.
    assert HGRN2Attention(**BASE | dict(num_heads=5)).num_heads == 2
    with pytest.raises(ValueError, match="num_heads"):
        HGRN2Attention(**BASE | dict(num_heads=5, expand_ratio=None))
    with pytest.raises(ValueError, match="num_heads"):
        HGRN2Attention(**BASE | dict(expand_ratio=None))
    with pytest.raises(ValueError, match="num_heads"):
        HGRN2Attention(hidden_size=64)  # FLA's expand_ratio=128: 0 heads


def test_head_dim_shapes():
    # 6 heads of 24 x 24 on a 40-wide layer: everything between the input and
    # o_proj's output is 6 * 24 = 144 wide, split over 3 groups of 2 heads.
    model = HGRN2Attention(
        hidden_size=40,
        num_heads=6,
        expand_ratio=None,
        use_short_conv=True,
        head_dim=24,
        head_partitions=3,
    )
    assert (model.num_heads, model.head_f_dim, model.head_i_dim) == (6, 24, 24)
    shapes = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    assert shapes == {
        "q_proj.weight": (144, 40),
        "f_proj.weight": (144, 40),
        "i_proj.weight": (144, 40),
        "q_conv1d.weight": (144, 1, 4),
        "f_conv1d.weight": (144, 1, 4),
        "i_conv1d.weight": (144, 1, 4),
        "g_norm.weight": (144,),
        "o_proj.weight": (40, 144),
    }
    assert model(torch.randn(3, 40)).shape == (3, 40)


def test_head_dim_validation():
    # head_dim needs num_heads, and does not combine with expand_ratio.
    with pytest.raises(ValueError, match="head_dim"):
        HGRN2Attention(hidden_size=40, num_heads=6, head_dim=24)  # expand_ratio=128
    with pytest.raises(ValueError, match="head_dim"):
        HGRN2Attention(hidden_size=40, expand_ratio=None, head_dim=24)
    with pytest.raises(ValueError, match="head_dim"):
        HGRN2Attention(hidden_size=40, num_heads=6, expand_ratio=None, head_dim=0)


def test_lower_bound_on_vm():
    """
    A deep layer's bound, decays in [0.9, 1], compiles partitioned, and on the
    V80 VM tracks a float64 torch run.
    """
    from vollo_model_zoo import vm

    torch.manual_seed(0)
    model = HGRN2Attention(**BASE, head_partitions=2)
    bound = 0.9 + 0.05 * torch.rand(model.num_heads * model.head_f_dim)
    model = HGRN2Attention(**BASE, head_partitions=2, lower_bound=bound).eval()
    _perturb(model)
    ref = HGRN2Attention(**BASE, lower_bound=bound.double()).double().eval()
    ref.load_state_dict(model.state_dict(), strict=True)

    x = torch.randn(128, BASE["hidden_size"])
    with torch.no_grad():
        expected = ref(x.double()).numpy()
    program = vm._vollo_compile(
        model,
        x[:2],
        time_axis=0,
        config=vm.CONFIGS["V80"],
        allow_dynamic_weights=True,
    )
    sim = program.to_vm()
    actual = np.stack([np.asarray(sim.run(x[t].numpy())) for t in range(128)])
    actual = actual.reshape(128, -1)
    error = np.sqrt(((actual - expected) ** 2).mean() / (expected**2).mean())
    assert error < 0.01, error


def test_lower_bound_validation():
    with pytest.raises(ValueError, match="lower_bound"):
        HGRN2Attention(**BASE, lower_bound=torch.zeros(BASE["hidden_size"] + 1))
