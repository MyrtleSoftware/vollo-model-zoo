import numpy as np
import pytest
import torch
import vollo_torch

from vollo_model_zoo.models.hgrn import HGRNAttention

# Small enough for a quick test.
BASE = dict(hidden_size=64)

# FLA's defaults, then each option the port implements, one at a time.
OPTIONS = {
    "default": dict(),
    "expand_ratio=2": dict(expand_ratio=2),
    "short_conv": dict(use_short_conv=True),
    "conv_size=3": dict(use_short_conv=True, conv_size=3),
    "conv_bias": dict(use_short_conv=True, conv_bias=True),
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
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_hgrn_matches_fla(options: dict):
    from fla.layers.hgrn import HGRNAttention as FLAHGRNAttention

    kwargs = BASE | options
    torch.manual_seed(0)

    fla = FLAHGRNAttention(**kwargs).cuda().float().eval()
    _perturb(fla)

    # This is how a customer loads trained FLA weights: no conversion.
    zoo = HGRNAttention(**kwargs).cuda().eval()
    zoo.load_state_dict(fla.state_dict(), strict=True)

    # In eval mode, without gradients and for T <= 64, FLA runs its fp32
    # fused_recurrent kernel.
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
def test_every_layer_of_a_stack_matches_fla():
    """
    Each layer of a stacked FLA HGRN model, given the lower bound the docstring
    computes from the model's `lower_bounds`, matches the layer as FLA runs it.
    """
    from fla.models import HGRNConfig, HGRNModel

    torch.manual_seed(0)
    config = HGRNConfig(hidden_size=64, num_hidden_layers=3, vocab_size=32)
    fla = HGRNModel(config).cuda().float().eval()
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
        # As FLA builds each layer from the config, whose norm_eps is not the
        # layer's default.
        zoo = HGRNAttention(
            hidden_size=64, norm_eps=config.norm_eps, lower_bound=bounds[layer]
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


@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool):
    """
    `fp32` must cover the state update, h + s * (u - h): the subtract, the
    gate multiply and the add. An op that the compiler cannot run in fp32
    silently stays bf16, so read the precision back from the NNIR (see
    AGENTS.md, "observing the NNIR").
    """
    model = HGRNAttention(**BASE, fp32=fp32)
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"

    # The decay is applied as its complement, the input gate, so there is no
    # exp(g) to cover: the layer has none.
    assert not [line for line in lines if "op: Exp" in line]

    # Every pointwise op on one timestep's state [D] (the layer's own
    # activations are [T, D]): the subtract, the gate multiply and the add.
    shape = f"- [{model.input_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert [line.split("op: ")[1].split(" ")[0] for line in updates] == [
        "Sub",
        "Mul",
        "Add",
    ], updates
    assert all(precision in line for line in updates), updates


def test_lower_bound_on_vm():
    """
    A deep layer's bound, forget gates in [0.9, 1], compiles, and on the V80
    VM tracks a float64 torch run.
    """
    from vollo_model_zoo import vm

    torch.manual_seed(0)
    bound = 0.9 + 0.05 * torch.rand(BASE["hidden_size"])
    model = HGRNAttention(**BASE, lower_bound=bound).eval()
    _perturb(model)
    ref = HGRNAttention(**BASE, lower_bound=bound.double()).double().eval()
    ref.load_state_dict(model.state_dict(), strict=True)

    x = torch.randn(128, BASE["hidden_size"])
    with torch.no_grad():
        expected = ref(x.double()).numpy()
    program = vm._vollo_compile(model, x[:2], time_axis=0, config=vm.CONFIGS["V80"])
    sim = program.to_vm()
    actual = np.stack([np.asarray(sim.run(x[t].numpy())) for t in range(128)])
    actual = actual.reshape(128, -1)
    error = np.sqrt(((actual - expected) ** 2).mean() / (expected**2).mean())
    assert error < 0.01, error


def test_lower_bound_validation():
    with pytest.raises(ValueError, match="lower_bound"):
        HGRNAttention(**BASE, lower_bound=torch.zeros(BASE["hidden_size"] + 1))
