import importlib

import numpy as np
import pytest
import torch
import vollo_compiler
import vollo_torch

# A hyphenated file is importable only by name.
lightning_attn = importlib.import_module("vollo_model_zoo.models.lightning-attn")
MiniMaxLightningAttention = lightning_attn.MiniMaxLightningAttention

# Small enough for a quick test: 2 heads of 32, or 4 of 16, in a 4-layer
# model, so that layer_idx moves the decays.
BASE = dict(hidden_size=64, num_attention_heads=2, num_hidden_layers=4)

# MiniMaxConfig's defaults, then each option the port implements, one at a
# time. The decays depend only on the layer, so the layers are swept.
OPTIONS = {
    "default": dict(),
    "layer_idx=1": dict(layer_idx=1),
    "layer_idx=2": dict(layer_idx=2),
    # The last layer: its decays are within ~1e-5 of 1.
    "layer_idx=3": dict(layer_idx=3),
    "num_attention_heads=4": dict(num_attention_heads=4),
    # head_dim apart from hidden_size // num_attention_heads.
    "head_dim=24": dict(head_dim=24),
}


def _perturb(model: torch.nn.Module) -> None:
    """
    Move every parameter off its initial value: an all-ones norm weight, or a
    zero bias, would hide a wrong mapping.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))


def _hf_layer(**kwargs) -> torch.nn.Module:
    from transformers.models.minimax.configuration_minimax import MiniMaxConfig
    from transformers.models.minimax.modeling_minimax import (
        MiniMaxLightningAttention as HFMiniMaxLightningAttention,
    )

    layer_idx = kwargs.pop("layer_idx", 0)
    # A block of 8 steps, so T = 32 runs the chunked forward over 4 blocks
    # (its default, 256, would be one block).
    config = MiniMaxConfig(**kwargs, block_size=8)
    return HFMiniMaxLightningAttention(config, layer_idx)


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS.keys())
def test_lightning_attn_matches_transformers(options: dict):
    kwargs = BASE | options
    torch.manual_seed(0)

    hf = _hf_layer(**kwargs).float().eval()
    _perturb(hf)

    # This is how a customer loads trained weights: no conversion.
    zoo = MiniMaxLightningAttention(**kwargs).eval()
    zoo.load_state_dict(hf.state_dict(), strict=True)

    # transformers' layer is pure torch, so this runs on the CPU, in fp32.
    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"])

    with torch.no_grad():
        # (hidden_states, position_embeddings, attention_mask) -> (y, state)
        expected = hf(x, None, None)[0][0].numpy()  # [1, T, D] -> [T, D]
        actual = zoo(x[0]).numpy()  # [T, D]

    # Both are fp32 torch on the CPU (observed <= 7e-7).
    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-6, atol=1e-6, err_msg=f"step {t}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA's kernels need CUDA")
@pytest.mark.parametrize("layer_idx, num_layers", [(0, 4), (2, 4), (3, 24)])
@pytest.mark.parametrize("heads", [2, 4])
def test_recurrence_matches_fla(heads: int, layer_idx: int, num_layers: int):
    """
    The step against FLA's lightning-attention op. FLA's op has its own
    decays (see the class docstring), so the step is built with those: this
    checks the recurrence, and the transformers test the layer's decays.
    """
    from fla.ops.lightning_attn import fused_recurrent_lightning_attn

    torch.manual_seed(0)
    T, d = 32, 16
    # FLA's per-head log-decay, as fused_recurrent_lightning_attn computes it.
    g_gamma = -(8 / heads * (1 - layer_idx / num_layers)) * torch.arange(
        heads, dtype=torch.float
    )
    step = lightning_attn._LightningAttentionStep(g_gamma.exp(), d, d, fp32=True)
    scan = vollo_torch.nn.Scan(step).cuda()

    q, k, v = torch.randn(3, 1, T, heads, d, device="cuda")

    with torch.no_grad():
        # The layer does not scale q, so neither does the op here.
        expected, _ = fused_recurrent_lightning_attn(
            q, k, v, layer_idx, num_layers, scale=1.0
        )
        expected = expected[0].reshape(T, heads * d).cpu().numpy()
        actual = scan(
            [t[0].reshape(T, heads * d) for t in (q, k, v)],
            torch.zeros(heads, d, d, device="cuda"),
            input_axis=[0] * 3,
            output_axis=0,
        )
        actual = actual.cpu().numpy()  # [T h*d]

    # The outputs are unnormalised (tens), so fp32 rounding reaches
    # ~3e-6 absolute.
    for t in range(T):
        np.testing.assert_allclose(
            actual[t], expected[t], rtol=1e-5, atol=1e-5, err_msg=f"step {t}"
        )


@pytest.mark.parametrize("head_partitions", [None, 1, 2, 3, 6])
def test_partitioned_matches_transformers(head_partitions: int | None):
    """
    transformers' state dict loads strictly into a layer, partitioned or not,
    and its state dict loads back into transformers' layer, lacking only its
    decay buffers.
    """
    kwargs = BASE | dict(hidden_size=96, num_attention_heads=6)
    torch.manual_seed(0)

    hf = _hf_layer(**kwargs).float().eval()
    _perturb(hf)
    zoo = MiniMaxLightningAttention(**kwargs, head_partitions=head_partitions)
    zoo.load_state_dict(hf.state_dict(), strict=True)
    zoo.eval()

    T = 32
    x = torch.randn(1, T, kwargs["hidden_size"])
    with torch.no_grad():
        expected = hf(x, None, None)[0][0].numpy()  # [T, D]
        actual = zoo(x[0]).numpy()  # [T, D]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    # The decay buffers are not in the zoo's state dict (see the class).
    back = _hf_layer(**kwargs)
    missing, unexpected = back.load_state_dict(zoo.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {"slope_rate", "query_decay", "key_decay", "diagonal_decay"}
    for name, t in back.state_dict().items():
        if name in hf.state_dict() and name not in missing:
            assert torch.equal(t, hf.state_dict()[name]), name


def test_load_refuses_another_layer():
    hf = _hf_layer(**BASE, layer_idx=1)
    zoo = MiniMaxLightningAttention(**BASE, layer_idx=2)
    with pytest.raises(ValueError, match="slope_rate"):
        zoo.load_state_dict(hf.state_dict(), strict=True)


def test_load_refuses_another_head_count():
    # 2 heads of 32 and 4 of 16 share every parameter's shape, so only the
    # decays tell them apart.
    hf = _hf_layer(**BASE)
    zoo = MiniMaxLightningAttention(**BASE | dict(num_attention_heads=4))
    with pytest.raises(ValueError, match="slope_rate"):
        zoo.load_state_dict(hf.state_dict(), strict=True)


@pytest.mark.parametrize("head_partitions", [1, 2, 3, 6])
def test_partitioned_matches_unpartitioned(head_partitions: int):
    kwargs = BASE | dict(hidden_size=96, num_attention_heads=6)
    torch.manual_seed(0)

    unpartitioned = MiniMaxLightningAttention(**kwargs)
    _perturb(unpartitioned)

    # The state-dict keys do not depend on the partitioning.
    partitioned = MiniMaxLightningAttention(**kwargs, head_partitions=head_partitions)
    partitioned.load_state_dict(unpartitioned.state_dict(), strict=True)

    x = torch.randn(16, kwargs["hidden_size"])

    with torch.no_grad():
        np.testing.assert_allclose(
            partitioned(x).numpy(),
            unpartitioned(x).numpy(),
            rtol=1e-6,
            atol=1e-6,
        )


def _vm_outputs(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    """
    The model compiled for V80, streamed over x's first axis on the VM.
    """
    traced, _ = vollo_torch.fx.prepare_shape(model, x[:2])
    nnir, _ = vollo_torch.fx.nnir.to_nnir(traced).streaming_transform(0)
    program = nnir.to_program(
        vollo_compiler.Config.amd_v80_c6b32(), allow_dynamic_weights=True
    )
    vm = program.to_vm()
    return np.stack([np.asarray(vm.run(x_t.numpy())).reshape(-1) for x_t in x])


@pytest.mark.parametrize("head_partitions", [None, 2])
def test_vm_matches_torch(head_partitions: int | None):
    """
    The compiled, streamed program on the VM against the torch model, at a
    bf16 tolerance. The transformers test checks the torch model; this checks
    that it compiles to the same thing, with heads of 32 lanes
    (vollo-compiler 29.1.0 miscompiles some per-head slices of a Linear's
    output at that width; see test_linear_attn.py).
    """
    torch.manual_seed(0)
    model = MiniMaxLightningAttention(**BASE, head_partitions=head_partitions)
    _perturb(model)
    model.eval()

    T = 24
    x = torch.randn(T, BASE["hidden_size"])
    with torch.no_grad():
        expected = model(x).numpy()  # [T, D]
    actual = _vm_outputs(model, x)

    error = np.abs(actual - expected).max() / np.abs(expected).max()
    assert error < 3e-2, error


@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_keeps_slow_decays(fp32: bool):
    """
    The decay is a constant, so its precision cannot be read from the NNIR:
    run a decay of 1 - 2**-10 on the VM, which bf16 rounds to 1. The state is
    written once, at t = 0, and then only read.
    """
    h, d, T = 1, 32, 256

    class _Recurrence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            decay = torch.tensor([1 - 2.0**-10])
            step = lightning_attn._LightningAttentionStep(decay, d, d, fp32)
            self.scan = vollo_torch.nn.Scan(step)
            self.S0 = torch.nn.Buffer(torch.zeros(h, d, d), persistent=False)

        def forward(self, x):
            q, k, v = x[:, :d], x[:, d : 2 * d], x[:, 2 * d :]
            return self.scan([q, k, v], self.S0, input_axis=[0] * 3, output_axis=0)

    x = torch.zeros(T, 3 * d)
    x[0, d:] = 1 / d  # k, v at t = 0: S = 1/d**2 everywhere
    x[1:, :d] = 1  # q from t = 1: o = sum of S's column = a**t / d
    actual = _vm_outputs(_Recurrence(), x)[:, 0] * d  # [T]

    a = 1 - 2.0**-10
    expected = a ** np.arange(T) if fp32 else np.ones(T)
    np.testing.assert_allclose(actual[1:], expected[1:], rtol=1e-2)


@pytest.mark.parametrize("head_partitions", [None, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_fp32_reaches_the_state(fp32: bool, head_partitions: int | None):
    """
    `fp32` must cover the decay multiply and the state update. An op that the
    compiler cannot run in fp32 silently stays bf16, so read the precision
    back from the NNIR (see AGENTS.md, "observing the NNIR").
    """
    model = MiniMaxLightningAttention(
        **BASE | dict(num_attention_heads=4), fp32=fp32, head_partitions=head_partitions
    )
    x = torch.randn(4, BASE["hidden_size"])
    nnir = vollo_torch.fx.nnir.to_nnir(vollo_torch.fx.prepare_shape(model, x)[0])
    lines = str(nnir).splitlines()

    precision = "activation_precision: F32" if fp32 else "activation_precision: Bf16"
    groups = len(model.scans)

    # The decay is a constant: there is no Exp.
    assert not [line for line in lines if "op: Exp" in line]

    # Every pointwise op producing a group's state [h, d, d] (a partitioned
    # line ends in "core(s) p"): the decay multiply, the outer product and
    # their sum. No other op has this shape.
    h = model.num_heads // groups
    shape = f"- [{h}, {model.head_dim}, {model.head_dim}]"
    updates = [line for line in lines if "Pointwise" in line and shape in line]
    assert len(updates) == 3 * groups, updates
    assert all(precision in line for line in updates), updates


@pytest.mark.parametrize("head_partitions", [0, 4, 7])
def test_head_partitions_validation(head_partitions: int):
    with pytest.raises(ValueError, match="head_partitions"):
        MiniMaxLightningAttention(
            **BASE | dict(hidden_size=96, num_attention_heads=6),
            head_partitions=head_partitions,
        )


@pytest.mark.parametrize("layer_idx", [-1, 4])
def test_layer_idx_validation(layer_idx: int):
    with pytest.raises(ValueError, match="layer_idx"):
        MiniMaxLightningAttention(**BASE, layer_idx=layer_idx)
