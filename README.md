# Vollo model zoo

This repo is a collection of example models (written in PyTorch) that you can
compile with the [Vollo SDK](https://vollo.myrtle.ai/latest/installation.html)
to perform low-latency inference on a variety of FPGA accelerators.

Models in the zoo include:

| Category              | Model                                                 | Implementation                                                                                                                                        |
| :-------------------- | :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Dense**             | [Basic MLPs](#basic-multilayer-perceptrons-mlp)       | [`slp.py`](./vollo_model_zoo/models/slp.py), [`mlp.py`](./vollo_model_zoo/models/mlp.py), [`mlp-res-rms.py`](./vollo_model_zoo/models/mlp-res-rms.py) |
|                       | [SwiGLU FFN](#transformers-swiglu-feed-forward-block) | [`ffn-swiglu.py`](./vollo_model_zoo/models/ffn-swiglu.py)                                                                                             |
|                       | [ResMLP](#resmlp)                                     | [`resmlp.py`](./vollo_model_zoo/models/resmlp.py)                                                                                                     |
|                       | [Mixture of Experts](#mixture-of-experts-moe-block)   | [`moe.py`](./vollo_model_zoo/models/moe.py)                                                                                                           |
| **Convolutional**     | [Basic CNN](#basic-convolutional-neural-networks-cnn) | [`cnn.py`](./vollo_model_zoo/models/cnn.py)                                                                                                           |
|                       | [TCN](#tcn)                                           | [`tcn.py`](./vollo_model_zoo/models/tcn.py)                                                                                                           |
|                       | [WaveNet](#wavenet)                                   | [`wavenet.py`](./vollo_model_zoo/models/wavenet.py)                                                                                                   |
|                       | [MobileNet](#mobilenet)                               | [`mobilenet.py`](./vollo_model_zoo/models/mobilenet.py)                                                                                               |
| **Recurrent**         | [LSTM](#lstm)                                         | [`lstm.py`](./vollo_model_zoo/models/lstm.py)                                                                                                         |
|                       | [QEC LSTM decoder](#qec-lstm-decoder)                 | [`qec-lstm.py`](./vollo_model_zoo/models/qec-lstm.py)                                                                                                 |
|                       | [GRU](#gru)                                           | [`gru.py`](./vollo_model_zoo/models/gru.py)                                                                                                           |
|                       | [RNN-T](#rnn-t)                                       | [`rnnt.py`](./vollo_model_zoo/models/rnnt.py), [`stateless-rnnt.py`](./vollo_model_zoo/models/stateless-rnnt.py)                                      |
| **State space**       | [S3/S4/S5 (SSM)](#s3s4s5)                             | [`ssm.py`](./vollo_model_zoo/models/ssm.py)                                                                                                           |
|                       | [Mamba](#mamba)                                       | [`mamba1.py`](./vollo_model_zoo/models/mamba1.py)                                                                                                     |
|                       | [Mamba-2](#mamba-2)                                   | [`mamba2.py`](./vollo_model_zoo/models/mamba2.py)                                                                                                     |
|                       | [Nano LLM](#nano-llm)                                 | [`nano-llm.py`](./vollo_model_zoo/models/nano-llm.py)                                                                                                 |
| **Softmax attention** | [Sliding window attention](#sliding-window-attention) | [`swa.py`](./vollo_model_zoo/models/swa.py)                                                                                                           |
|                       | [AlphaQubit](#alphaqubit)                             | [`alphaqubit.py`](./vollo_model_zoo/models/alphaqubit.py)                                                                                             |
| **Delta rule**        | [Gated DeltaNet](#gated-deltanet)                     | [`gated-deltanet.py`](./vollo_model_zoo/models/gated-deltanet.py)                                                                                     |
|                       | [DeltaNet](#deltanet)                                 | [`delta-net.py`](./vollo_model_zoo/models/delta-net.py)                                                                                               |
|                       | [Gated DeltaProduct](#gated-deltaproduct)             | [`gated-deltaproduct.py`](./vollo_model_zoo/models/gated-deltaproduct.py)                                                                             |
|                       | [Kimi Delta Attention](#kimi-delta-attention)         | [`kda.py`](./vollo_model_zoo/models/kda.py)                                                                                                           |
|                       | [Gated DeltaNet 2](#gated-deltanet-2)                 | [`gdn2.py`](./vollo_model_zoo/models/gdn2.py)                                                                                                         |
| **Linear attention**  | [Linear attention](#linear-attention)                 | [`linear-attn.py`](./vollo_model_zoo/models/linear-attn.py)                                                                                           |
|                       | [Gated Linear Attention](#gated-linear-attention-gla) | [`gla.py`](./vollo_model_zoo/models/gla.py)                                                                                                           |
|                       | [Simple GLA](#simple-gla)                             | [`simple-gla.py`](./vollo_model_zoo/models/simple-gla.py)                                                                                             |
|                       | [Based](#based)                                       | [`based.py`](./vollo_model_zoo/models/based.py)                                                                                                       |
| **Retention**         | [RetNet](#retnet-multi-scale-retention)               | [`multiscale-retention.py`](./vollo_model_zoo/models/multiscale-retention.py)                                                                         |
|                       | [YOCO gated retention](#yoco-gated-retention)         | [`yoco-gated-retention.py`](./vollo_model_zoo/models/yoco-gated-retention.py)                                                                         |
|                       | [Lightning Attention](#lightning-attention)           | [`lightning-attn.py`](./vollo_model_zoo/models/lightning-attn.py)                                                                                     |
| **RWKV**              | [RWKV-6](#rwkv-6)                                     | [`rwkv6.py`](./vollo_model_zoo/models/rwkv6.py)                                                                                                       |
|                       | [RWKV-7](#rwkv-7)                                     | [`rwkv7.py`](./vollo_model_zoo/models/rwkv7.py)                                                                                                       |
| **HGRN**              | [HGRN](#hgrn)                                         | [`hgrn.py`](./vollo_model_zoo/models/hgrn.py)                                                                                                         |
|                       | [HGRN2](#hgrn2)                                       | [`hgrn2.py`](./vollo_model_zoo/models/hgrn2.py)                                                                                                       |
| **Slot memory**       | [ABC](#abc)                                           | [`abc.py`](./vollo_model_zoo/models/abc.py)                                                                                                           |
|                       | [Gated Slot Attention](#gated-slot-attention-gsa)     | [`gsa.py`](./vollo_model_zoo/models/gsa.py)                                                                                                           |

See the [quick-start](#-quick-start) section to find out how to run the VM
and calculate the compute-latency for any of these models.

## ⚡ Quick start

Pre-requisites:

- Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for dependency management.

Then try a model out:

```fish
uv run zoo wavenet
```

To see all available models (as well as other options), run:

```fish
uv run zoo --help
```

Each model file also runs on its own, without this repo: `uv run` reads the
dependencies from the file's header and prints the VM estimate of each size.[^1]

```fish
uv run vollo_model_zoo/models/wavenet.py   # or a copy of it, anywhere
```

[^1]: The one exception is `nano-llm.py`, which builds on `mamba2.py` and needs
    a copy of it in the same directory.

## 📊 Benchmarks

The [**benchmark website**](https://myrtlesoftware.github.io/vollo-model-zoo/)
plots the latency of every model in the zoo, at every size and over every
version benchmarked:

- **FPGA**: the p99 latency measured on physical hardware, including
  host\<->accelerator IO.
- **VM**: the compute latency from a (near cycle-accurate) software model,
  without IO.

## 🐘 Models

### Basic multilayer perceptrons (MLP)

Code/models:

- [`slp.py`](./vollo_model_zoo/models/slp.py)
- [`mlp.py`](./vollo_model_zoo/models/mlp.py)
- [`mlp-res-rms.py`](./vollo_model_zoo/models/mlp-res-rms.py)

Multilayer perceptrons are the memory-backbone of modern deep learning
architectures, an MLP layer/block at its core is a combination of:

1. A linear layer (`Wx + b`)
2. A non-linear activation function.

Vollo can handle all the things you might need in an MLP, including
normalization and residual connections. In addition,
[mlp-res-rms](./vollo_model_zoo/models/mlp-res-rms.py) showcases a variety of
activation-functions available on Vollo, including:

- ReLU
- Sigmoid
- Tanh
- Softplus
- SiLU
- ELU

Some of these are _first-class_ (i.e. have hardware support) whilst others are
composed of simpler operations.

### Transformer++'s SwiGLU feed-forward block

Code/models: [ffn-swiglu.py](./vollo_model_zoo/models/ffn-swiglu.py)

This is the feed-forward block, popularized by
[Llama](https://arxiv.org/abs/2407.21783)/Mistral, that you'll find in many
modern transformer architectures. It consists of:

1. An up-projecting linear layer
2. A gated activation function (SwiGLU),
3. A final down-projecting linear layer.

This block is a key component of the transformer architecture and is
responsible for processing the output of the attention mechanism. In our
[implementation](./vollo_model_zoo/models/ffn-swiglu.py) of this block we
demonstrate how to implement a fused calculation of the gate/value activation
(as would often be done to optimize a GPU program) to highlight how this
premature optimization can actually slow a Vollo program.

### ResMLP

Code/model: [resmlp.py](./vollo_model_zoo/models/resmlp.py)

[ResMLP](https://arxiv.org/pdf/2105.03404) is a pure MLP-based architecture
inspired by the "MLP-Mixer" family of models. It removes convolutions and
self-attention entirely, replacing them with stacked residual MLP blocks that
mix information across tokens and channels using only linear layers and
non-linearities. ResMLP attains SoTA accuracy/complexity trade-offs on
fixed-input-length tasks like ImageNet.

A typical ResMLP block consists of two residual sublayers:

- Token mixing MLP:
  - Operates across the sequence (or patch) dimension.
  - Implemented as a linear projection over tokens.
- Channel mixing MLP:
  - Standard per-token feed-forward network:
  - Linear up-projection.
  - Non-linearity.
  - Linear down-projection.

The Vollo implementation also showcases the GELU activation function.

### Mixture of experts (MoE) block

Code/model: [moe.py](./vollo_model_zoo/models/moe.py)

<p align="center">
  **⚠️ This model is currently experimental ⚠️**
</p>

<p align="center">
  **If you are interested in MoE please contact Myrtle to find out about upcoming improvements**
</p>

Mixture-of-Experts replaces a single feed-forward block with multiple parallel
experts, and a learned gating network that routes tokens to a sparse subset of
them.

A MoE block typically consists of:

1. A gating linear layer that produces routing logits
2. A Top-k selection (usually `k=1` or `k=2`)
3. Several independent expert FFNs
4. A weighted combination of selected expert outputs

This architecture is widely used in SoTA large-scale models such as:

- Switch Transformers
- OpenAI's OSS models

Mixture-of-Experts increase model capacity (parameter count) without increasing
the computational cost per token, by activating only a subset of the experts
for each input. This allows for more efficient scaling of model capacity
compared to dense architectures.

### Basic convolutional neural networks (CNN)

Code/models: [cnn.py](./vollo_model_zoo/models/cnn.py)

Convolutional Neural Networks are designed for spatially structured inputs
(images, spectrograms, feature maps).

A standard CNN block typically consists of:

1. Convolution layer
2. Activation
3. Normalization
4. Optional residual connection

Vollo has comprehensive first-class support for 1D causal convolutions.

### TCN

Code/model: [tcn.py](./vollo_model_zoo/models/tcn.py)

[Temporal Convolutional Networks (TCN)](https://arxiv.org/pdf/1803.01271) are a
1D convolutional architecture designed for sequence modeling. It uses:

1. **Causal Convolutions**: Ensuring that there is no information leakage from
   future to past.
2. **Dilated Convolutions**: Allowing the network to have a large receptive
   field with fewer layers.
3. **Residual Connections**: Helping to train deep networks.

TCNs often outperform RNNs (like LSTMs and GRUs) on a variety of sequence
modeling tasks while being more parallelizable.

### WaveNet

Code/model: [`wavenet.py`](./vollo_model_zoo/models/wavenet.py)

[WaveNet](https://arxiv.org/pdf/1609.03499) was a seminal work from Google
for generating raw audio waveforms which advanced the SoTA in text-to-speech.
WaveNet is a deep convolutional neural network that uses dilated convolutions
to reduce parameter count while maintaining a large receptive field. This is
crucial for the high temporal sampling frequency (kHz) for raw audio.

### MobileNet

Code/model: [`mobilenet.py`](./vollo_model_zoo/models/mobilenet.py)

MobileNet is a family of efficient convolutional neural networks designed for
low-latency and resource-constrained environments. The core architectural idea
is the use of depthwise separable convolutions, which significantly reduce
compute and parameter count compared to standard convolutions. This is done by
factorizing a standard convolution into two separate layers:

- Depthwise convolution (i.e. `groups == in_channels == out_channels`)
- Pointwise 1×1 convolution (i.e. linear layers)

In the Vollo model zoo implementation we focus on the canonical
depthwise-pointwise factorisation pattern in 1D.

### LSTM

Code/model: [`lstm.py`](./vollo_model_zoo/models/lstm.py)

Long Short-Term Memory (LSTM) is a recurrent neural network (RNN) architecture
that uses a series of gates to control the flow of information, allowing it to
capture long-term dependencies in sequential data while mitigating the
vanishing gradient problem common in vanilla RNNs.

A standard LSTM cell consists of:

1. **Forget gate**: Decides what information to discard from the cell state.
2. **Input gate**: Decides what new information to store in the cell state.
3. **Output gate**: Decides what part of the cell state to output.

Vollo has first-class support for `torch.nn.LSTM`, allowing for efficient
streaming inference of multi-layer, biased, and batch-first LSTM models.

### QEC LSTM decoder

Code/model: [`qec-lstm.py`](./vollo_model_zoo/models/qec-lstm.py)

A streaming surface-code decoder for the real-time loop of a quantum computer.
Each inference takes one round of syndrome defects and updates a 2-layer LSTM;
the head outputs the logit that the logical qubit has flipped, and the final
round also carries the defects recomputed from the data-qubit readout. It
follows [Varbanov et al. 2023](https://arxiv.org/abs/2307.03280), after
[Baireuther et al. 2018](https://arxiv.org/abs/1705.07855) and
[Baireuther et al. 2019](https://arxiv.org/abs/1804.02926), minus the paper's
training-only auxiliary head.

The decoder has to keep up with the QEC round, about 1.1 µs on
[Google Willow](https://arxiv.org/abs/2408.13687) and 700 ns on the QuTech
device in [Ali et al. 2024](https://arxiv.org/abs/2403.00706).

The file shows a latency-minded head: a logit instead of a sigmoid, and two
summed `Linear`s instead of a concatenation. With `soft=True` the inputs are the
analog-readout defect probabilities and leakage flags of Ali et al., which
doubles the input width for almost no extra latency.

### GRU

Code/model: [`gru.py`](./vollo_model_zoo/models/gru.py)

Gated Recurrent Unit (GRU) is a recurrent neural network (RNN) architecture
designed to capture dependencies at different time scales. It simplifies the
standard LSTM architecture by merging the cell state and hidden state, and
using fewer gates.

A GRU cell consists of:

1. **Reset gate**: Determines how much of the past information to forget.
2. **Update gate**: Controls how much of the previous state is carried over to
   the current state.

Through the scan API, Vollo can efficiently perform streaming inference for GRU
models, allowing for high-performance recurrent computations. In addition, the
GRU example demonstrates how to use select `fp32` operations to keep the hidden
state in full precision, as is often required to prevent numerical errors
accumulating over long sequences.

### RNN-T

Code/models: [`rnnt.py`](./vollo_model_zoo/models/rnnt.py) and
[`stateless-rnnt.py`](./vollo_model_zoo/models/stateless-rnnt.py)

RNN-Transducer (RNN-T) is a streaming automatic speech recognition (ASR)
architecture that converts audio to text as it arrives. It consists of three
components:

1. **Encoder**: processes incoming acoustic features.
2. **Predictor**: processes previously emitted tokens.
3. **Joint network**: combines the encoder and predictor representations to
   produce token scores.

RNN-T decoding is dynamic: depending on the joint output, inference either
advances to the next audio frame or feeds a newly emitted token back through
the predictor. The host therefore drives the decoding loop rather than the
whole RNN-T compiling to one fixed graph.

Instead of compiling the three components separately, the example fuses the
joint network with both of its upstream networks, producing two entry points and
saving a host-device round trip per decoding step:

- `prediction_joint`: token embedding + encoder representation → prediction
  representation + scores
- `encoder_joint`: two consecutive feature frames + prediction
  representation → encoder representation + scores

The encoder takes a pair of frames because it is multirate: `pre_rnn` advances
once per frame and `post_rnn` once per pair, so passing the pair together keeps
the compiled step fixed-rate, as `vollo_torch.nn.Scan` and the streaming
transform require.

Together the entry points demonstrate several Vollo features:

- **Multi-model programs**: both entry points are compiled into a single Vollo
  program and selected by the host at runtime.
- **Weight aliasing**: both entry points share the same joint network module,
  so its weights are stored only once.
- **Multiple inputs and outputs**: each entry point passes feature frames,
  representations and, in the stateless variant, recurrent state as separate
  tensors rather than one packed tensor.
- **FP8 weights**: the 49M configuration stores its weights in Vollo's 8-bit
  format, so larger models fit on the accelerator.

The two implementations differ in where recurrent state lives:
[`rnnt.py`](./vollo_model_zoo/models/rnnt.py) keeps it on the accelerator with
`vollo_torch.nn.LSTMCell` and `vollo_torch.nn.Scan`, while
[`stateless-rnnt.py`](./vollo_model_zoo/models/stateless-rnnt.py) exposes it as
explicit inputs and outputs for the host to manage.

Both files provide a small configuration for quick tests, a 23M BF16
configuration, and a 49M FP8 configuration.

### S3/S4/S5

Code/model: [ssm.py](./vollo_model_zoo/models/ssm.py)

State space (sequence) models (SSM) (later expanded to _simple_ and
_structured_) are discretizations of linear time-invariant systems:

```math
\begin{aligned}
h'(t) &= A h(t) + B x(t) \\
y(t) &= C h(t) + D x(t)
\end{aligned}
```

Where `h` is a hidden state, `x` is the input, and `y` is the output. Through
the scan API Vollo can efficiently perform inference through the recurrent
formulation. The Vollo exemplar is fully general in the parameterization of
`A..D`.

### Mamba

Code/model: [`mamba1.py`](./vollo_model_zoo/models/mamba1.py)
([FLA port](#fla-ports))

[Mamba](https://arxiv.org/pdf/2312.00752) is a modern selective structured
SSM that replaces self-attention with a learned, input-dependent recurrent
mechanism. Unlike transformers, which rely on quadratic-cost attention over the
full sequence, Mamba achieves linear-time complexity in sequence length while
maintaining strong long-range modeling capability.

At a high level, Mamba can be understood as a selective state space model: the
state update and output projection are dynamically modulated by the input at
each time step, allowing content-based reasoning without explicit attention.

The file is an [FLA port](#fla-ports), so a trained FLA Mamba layer loads
unchanged. The hidden state is `fp32` by default (`fp32=True`), as is often
required to prevent numerical errors accumulating over long sequences; the
sizes sweep both settings.

### Mamba 2

Code/model: [`mamba2.py`](./vollo_model_zoo/models/mamba2.py)
([FLA port](#fla-ports))

[Mamba-2](https://arxiv.org/abs/2405.21060) is the second generation of the Mamba
architecture and further develops the selective structured state space model
(SSM) framework introduced in Mamba. It retains the core idea of replacing
quadratic self-attention with a linear-time recurrent state update, while
introducing algorithmic and numerical improvements that make the model easier
to train, more stable, and more efficient on modern hardware.

Conceptually, Mamba-2 reformulates the selective SSM update to better align with
matrix multiplication primitives commonly used in deep learning accelerators.
This allows the recurrent computation to be expressed in a way that improves
parallelism and throughput without sacrificing the linear scaling with sequence
length that characterizes the Mamba family.

Like Mamba, Mamba-2 performs **input-dependent state updates**, enabling
content-aware sequence modeling without explicit attention.

The file is an [FLA port](#fla-ports), so a trained FLA Mamba-2 layer loads
unchanged. The hidden state is `fp32` by default (`fp32=True`); the sizes sweep
both settings.

This model demonstrates how to use the `vollo_torch.CorePartition` API to
explicitly partition the model across Vollo's cores. The heads are split into
`head_partitions` groups, one per accelerator core, with each group's
projections, depthwise convolution and scan wrapped in a
`vollo_torch.CorePartition` so that the cores work on independent heads rather
than sharing one wide recurrence. This reduces cross-core communication. The
final RMS norm and output projection are partitioned along with them, under
`distributed_norm` (on by default). The state dict is FLA's however the layer
is partitioned.

### Nano LLM

Code/model: [`nano-llm.py`](./vollo_model_zoo/models/nano-llm.py)

<p align="center">
  **⚠️ This model is currently experimental ⚠️**
</p>

<p align="center">
  **If you are interested in NanoLLM please contact Myrtle to find out about upcoming improvements**
</p>

NanoLLM is a decoder-only language model built from the zoo's
[Mamba-2](#mamba-2) mixer. The architecture follows
[nanochat](https://github.com/karpathy/nanochat), with the transformer's
self-attention layers swapped for Mamba-2 layers. This change was motivated to
improve inference: constant work and constant state per token. We trained the
model using the [nanochat](https://github.com/karpathy/nanochat) framework.
The resulting **140M parameter** NanoLLM reaches a validation **bits-per-byte
of 0.87356**, slightly ahead of a nanochat **transformer of 195M parameters**
trained on the same data at **0.919805**. This was further finetuned for chat
and reached a validation **bits-per-byte of 0.3826**. The table below details
the validation and test metrics.

| Model                    | Params | Val bpb  | CORE   | Finetuned Val bpb | Finetuned CORE |
| ------------------------ | ------ | -------- | ------ | ----------------- | -------------- |
| **NanoLLM (this model)** | 140M   | 0.87356  | 0.1187 | **0.3826**        | 0.1054         |
| nanochat transformer     | 195M   | 0.919805 | 0.0959 | 0.3849            | 0.0675         |

Note that these are small models by LLM standards and the downstream scores
should be read as such.

Because the SSM state is recurrent rather than a growing KV cache, the streamed
program consumes **one token per inference** with all of its state resident in
tensor RAM — the cost per token is constant in the sequence length, which is
what makes autoregressive decode a good fit for Vollo. Token embedding stays on
the host; the compiled model takes embeddings and returns logits.

#### Mixed precision

NanoLLM is a full example of mixing three different precisions within one
model. Vollo computes in `bf16` by default but the NanoLLM model uses:

- **`ffn_fp8` — `fp8` weights for the MLP and the LM head.** These are the
  model's largest weight matrices, so storing them at `fp8` roughly halves the
  weight store the model occupies.
- **`bf16` for the Mamba-2 mixer.** The input/gate projections, depthwise
  convolution and the SSM's matrix-vector products run at Vollo's default
  precision.
- **`ssm_fp32` — `fp32` for the recurrent state** When set, the steps that
  carry information _between_ tokens are wrapped in
  `vollo_torch.Fp32Activations()` causing the recurrent hidden state (and the
  operations that update it) to be stored in `fp32`. This reduces numerical
  error accumulation over long sequences with the minimal overhead.

To convert a trained nanochat-style checkpoint to this model's state dict, see
`convert_state_dict` in [the tests](./tests/models/test_nano_llm.py). The tests also
include a demo with 140M parameter trained model with simple greedy-decoding.
Note that the trained checkpoint test reads an internal Myrtle mount
and skip when it isn't there.

### Sliding window attention

Code/model: [`swa.py`](./vollo_model_zoo/models/swa.py)

Sliding window (or _local_) attention is a form of attention that streams. Full
self-attention keeps every past timestep resident and re-attends over all of
them, so both the state and the work per new timestep grow with the sequence; a
window bounds the context to the last `window_size` timesteps, which fixes
both. This is the attention primitive in models such as
[Longformer](https://arxiv.org/abs/2004.05150) and
[Mistral](https://arxiv.org/abs/2310.06825).

The Vollo implementation is a pre-norm transformer block: a residual windowed
attention sublayer followed by a residual SwiGLU feed-forward sublayer, each
behind an RMSNorm. This model uses similar headwise partitioning as the zoo's
Mamba2 implementation.

The window is what lets attention stream. The attention step is wrapped in a
`vollo_torch.nn.Scan`, so the streaming transform turns a model written over a
whole sequence into a program that consumes one timestep per inference and
holds its K/V window in the accelerator's tensor RAM: the KV cache stays on the
card between inferences, and the host sends a single timestep rather than a
growing context. `window_size` fixes how much of it there is, so the state and
the work per inference are constant in the sequence length.

### AlphaQubit

Code/model: [`alphaqubit.py`](./vollo_model_zoo/models/alphaqubit.py)

A quantum computer protects its qubits by repeatedly measuring a set of parity
checks called _stabilisers_. A decoder reads that stream of measurements and
works out which errors occurred, and it has to keep up in real time. This model
is the real-time decoder of AlphaQubit 2 (AQ2-RT) for the surface code, from
[Senior et al.](https://arxiv.org/abs/2512.07737), the successor to
[AlphaQubit](https://arxiv.org/abs/2310.05900).

AQ2-RT is a recurrent transformer in which each stabiliser is a token: every
step takes a group of six measurement cycles, attention shares information
between the stabilisers, and a recurrent state per stabiliser (Griffin's
RG-LRU) carries history from one step to the next. At the end of an experiment
a separate readout network predicts whether the logical qubit flipped.

### Gated DeltaNet

Code/model: [`gated-deltanet.py`](./vollo_model_zoo/models/gated-deltanet.py)
([FLA port](#fla-ports))

[Gated DeltaNet](https://arxiv.org/abs/2412.06464) combines Mamba-2's gated
decay with the delta rule. Each head keeps a matrix state. Every token, the
state decays by a data-dependent scalar, then the delta rule reads what the
state already holds for the current key and writes back only the error:
`S += k (beta (v - S^T k))^T`. The output `S^T q` goes through a per-head
RMSNorm and an output gate.

This model shows how to take both of a step's reads, `S^T q` and `S^T k`,
from the old state in one matrix multiply, and how to exponentiate the gate in
`fp32` so that a decay close to 1 is not rounded to 1. With `num_v_heads` it
also shows Grouped Value Attention.

### DeltaNet

Code/model: [`delta-net.py`](./vollo_model_zoo/models/delta-net.py)
([FLA port](#fla-ports))

[DeltaNet](https://arxiv.org/abs/2406.06484) is the ungated ancestor of
[Gated DeltaNet](#gated-deltanet): the same delta-rule write, but the state
never decays. The file takes FLA's options, including a fixed or learned write
strength (`use_beta`), an output gate, and the choice of query/key activation
and normalisation.

It also shows unsupported ops written in a supported form: FLA's elu + 1 is a
`torch.where`, and the L1 norm's `|x|` is `torch.maximum(x, -x)`.

### Gated DeltaProduct

Code/model: [`gated-deltaproduct.py`](./vollo_model_zoo/models/gated-deltaproduct.py)
([FLA port](#fla-ports))

[DeltaProduct](https://arxiv.org/abs/2502.10297) generalises
[Gated DeltaNet](#gated-deltanet). After decaying the state once per token, it
applies `num_householder` (by default 2) delta-rule writes in sequence, each a
Householder-like factor `I - beta k k^T`. By default `beta` can reach 2, so a
factor can have a negative eigenvalue, which helps state tracking.

Each write depends on the one before it, yet the step still reads the old state
only once: dot products between the keys correct the later writes and the
output. An extra write therefore costs little in the recurrence; most of the
extra latency comes from the wider k, v and beta projections.

### Kimi Delta Attention

Code/model: [`kda.py`](./vollo_model_zoo/models/kda.py)
([FLA port](#fla-ports))

Kimi Delta Attention (KDA) is the linear-attention layer of
[Kimi Linear](https://arxiv.org/abs/2510.26692). It is
[Gated DeltaNet](#gated-deltanet) with a finer forget gate: each head decays its
state separately along every key dimension, rather than by one scalar.

The file shows a parameter stored in the shape Vollo needs: a parameter cannot
be reshaped in `forward`, so `A_log` is held per key lane and a load hook
repeats FLA's per-head values (the zoo therefore counts slightly more parameters
than FLA).

### Gated DeltaNet 2

Code/model: [`gdn2.py`](./vollo_model_zoo/models/gdn2.py)
([FLA port](#fla-ports))

[Gated DeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2) is
[Kimi Delta Attention](#kimi-delta-attention) with the delta rule's strength
`beta` split in two, an erase gate `b` for each key dimension and a write gate
`w` for each value dimension: `S = diag(exp(g)) S + k (w * v - S^T (b * k))^T`.

The erase gate only ever multiplies `k`, and the write gate `v`, so both are
applied before the `Scan` and the recurrence is KDA's.

### Linear attention

Code/model: [`linear-attn.py`](./vollo_model_zoo/models/linear-attn.py)
([FLA port](#fla-ports))

[Linear attention](https://arxiv.org/abs/2006.16236) is the simplest member of
the family. Queries and keys pass through a feature map, then each head keeps a
running sum `S += k v^T` and reads it as `S^T q`; there is no decay, gate or
delta rule. The file takes FLA's `elementwise_product` (the default), `t2r`,
`elu`, `relu` and `identity` feature maps, grouped-query attention
(`num_kv_heads`) and query/key normalisation. FLA's `hedgehog` and `dpfp`
feature maps and `do_feature_map_norm` are not ported.

The state only ever grows, so `fp32` matters even without a decay: in `bf16`, a
small write into a large state is rounded away.

### Gated Linear Attention (GLA)

Code/model: [`gla.py`](./vollo_model_zoo/models/gla.py)
([FLA port](#fla-ports))

[Gated Linear Attention](https://arxiv.org/abs/2312.06635) adds a forget gate
to [linear attention](#linear-attention): `S = diag(exp(g)) S + k v^T`, read as
`S^T q`. The gate `g` is data-dependent and different for each key dimension.
The file implements FLA's options, including grouped-query attention, short
convolutions, feature maps, output-gate variants and gate clamping.

`logsigmoid` is unsupported, so the gate is written with the identity
`logsigmoid(x) / n = softplus(-x) / -n`. Its `feature_map` accepts only relu,
sigmoid and silu/swish, to stay within the activation-function budget.

### Simple GLA

Code/model: [`simple-gla.py`](./vollo_model_zoo/models/simple-gla.py)
([FLA port](#fla-ports))

FLA's Simple GLA is [GLA](#gated-linear-attention-gla) with one forget gate per
head instead of one per key dimension.

The file shows FLA's short convolutions as `PaddedConv1d`, and grouped-query
attention (`num_kv_heads`) as a selection of key and value head slices.

### Based

Code/model: [`based.py`](./vollo_model_zoo/models/based.py)
([FLA port](#fla-ports))

[Based](https://arxiv.org/abs/2402.18668) is linear attention with a feature
map that approximates softmax attention: a second-order Taylor map, chosen so
that `phi(q) . phi(k)` is `1 + s + s^2 / 2` for the scaled dot product `s`. One
state accumulates `phi(k) v^T` and a second accumulates `phi(k)` for the
denominator; nothing ever decays. Only causal attention is ported.

The file computes the feature map as the product of two affine maps with
constant matrices, `(A x + a) * (B x + b)`, in place of FLA's slices, squares
and concatenation. It also shows a `Scan` with two states, passed as a list.

### RetNet (multi-scale retention)

Code/model: [`multiscale-retention.py`](./vollo_model_zoo/models/multiscale-retention.py)
([FLA port](#fla-ports))

[RetNet](https://arxiv.org/abs/2307.08621) replaces softmax attention with
_retention_: linear attention with a fixed decay per head,
`gamma = 1 - 2^(-5-h)`, and rotary position embeddings (RoPE) on the queries
and keys.

RoPE rotates `q` and `k` by an angle proportional to their position, which a
stream would have to count, and Vollo has no `sin` or `cos`. The file instead
carries RoPE's _phasor_, the `cos` and `sin` of the current position's angles,
as a second state: each step turns it by one fixed rotation and renormalises
it, so rounding cannot grow it over an unbounded stream.

Keep the default `fp32=True` for this model: in `bf16`, `gamma` rounds to 1 from
the fifth head on, and the phasor drifts.

### YOCO gated retention

Code/model: [`yoco-gated-retention.py`](./vollo_model_zoo/models/yoco-gated-retention.py)
([FLA port](#fla-ports))

[YOCO](https://arxiv.org/abs/2405.05254) ("You Only Cache Once") is a
decoder-decoder architecture whose self-decoder uses _gated retention_:
[RetNet](#retnet-multi-scale-retention)'s retention with the fixed decay
replaced by a data-dependent one per head. The file ports this layer; YOCO's
cross-decoder, which attends over an unbounded shared KV cache, is not ported.

RoPE is carried as a phasor state, as in RetNet. The file adds a `head_dim`
argument to set the head width independently of `hidden_size / num_heads`; left
unset, the layer is FLA's.

### Lightning Attention

Code/model: [`lightning-attn.py`](./vollo_model_zoo/models/lightning-attn.py)
([FLA port](#fla-ports))

[Lightning Attention](https://arxiv.org/abs/2501.08313) is MiniMax-01's
linear-attention layer. Each head's state decays by a constant,
`S = exp(-slope) S + k v^T`, and is read as `S^T q`. The per-head slopes follow
MiniMax's schedule over `layer_idx` and `num_hidden_layers`, so that deeper
layers forget more slowly.

FLA has only the kernel, so the file ports transformers'
`MiniMaxLightningAttention` and takes its arguments and state dict instead of
FLA's. The checkpoint must come from the `layer_idx` the zoo layer was built
with.

Keep the default `fp32=True` for this model: in `bf16`, the slowest head's decay
rounds to 1 from halfway through the layers on.

### RWKV-6

Code/model: [`rwkv6.py`](./vollo_model_zoo/models/rwkv6.py)
([FLA port](#fla-ports))

[RWKV-6 ("Finch")](https://arxiv.org/abs/2404.05892) is a linear-attention RNN
with a matrix-valued state per head. Each step decays every key lane of the
state by its own data-dependent amount and writes the outer product of key and
value. The output reads the state as it was before the update, plus a learned
"bonus" for the current token. Each projection sees its own data-dependent mix
of the current and previous token, the "token shift". The file ports FLA's
time-mixing layer.

The token shift is a parameterless `Scan` whose state is just the previous
token. FLA's output GroupNorm is unsupported as such, so each head's values are
centred before they are written to the state, and the GroupNorm becomes an
RMSNorm.

### RWKV-7

Code/model: [`rwkv7.py`](./vollo_model_zoo/models/rwkv7.py)
([FLA port](#fla-ports))

[RWKV-7 ("Goose")](https://arxiv.org/abs/2503.14456) updates its state with a
diagonal-plus-low-rank delta rule. Each step, each head's state is decayed per
key channel, partly erased along a normalised key by an amount the input
chooses, and then written with `k v^T`. The output is a per-head GroupNorm of
the read, plus a "bonus" for the current token.

The token shift and GroupNorm are handled as in [RWKV-6](#rwkv-6). The file adds
a `key_dim` argument to set the key width independently of `hidden_size`; left
unset, the layer is FLA's.

Every layer after the first blends its values towards the first layer's,
`v_first`, which FLA's `layer_idx` switches on. `forward` keeps the zoo's one
input, so a stack calls `forward_with_v_first`, which takes and returns
`v_first`, as the file's two-layer size does.

### HGRN

Code/model: [`hgrn.py`](./vollo_model_zoo/models/hgrn.py)
([FLA port](#fla-ports))

[HGRN](https://arxiv.org/abs/2311.04823) (Hierarchically Gated Recurrent Neural
Network) is the simplest of the gated linear RNNs: no heads and no matrix state,
just one forget gate per channel, `h = a h + (1 - a) silu(i)` with
`a = sigmoid(f)`. The recurrence is element-wise, so the cost per token is
dominated by the projections.

It is the simplest use of the scan API on a vector state, like
[S3/S4/S5](#s3s4s5), and needs neither dynamic weights nor `head_partitions`.
The step is written in the equal form `h + sigmoid(-f) (silu(i) - h)`:
`sigmoid(-f)` keeps its relative precision in `bf16` for a slow decay, where `a`
itself would round to 1.

What makes HGRN hierarchical is a lower bound on each layer's forget gate that
rises with depth, so deeper layers remember longer. FLA passes the bound to the
layer's `forward`; here `lower_bound` is a constructor argument, as it is
constant once trained, and the docstring shows how to compute it from FLA's
model.

### HGRN2

Code/model: [`hgrn2.py`](./vollo_model_zoo/models/hgrn2.py)
([FLA port](#fla-ports))

[HGRN2](https://arxiv.org/abs/2404.07904) expands [HGRN](#hgrn)'s state to a
matrix per head. The forget gate `f` does double duty, as a per-lane log-decay
`g = logsigmoid(f)` and as the key `k = 1 - sigmoid(f)`, so there is no separate
key projection: `S = diag(exp(g)) S + k i^T`, read as `S^T q`.

As in HGRN, the step avoids forming the decay where it would lose precision:
the key is `sigmoid(-f)` and the update is `S + k (i^T - S)`, equal to FLA's
with no `logsigmoid` or exponential.

The file adds a `head_dim` argument to set the head width independently of
`hidden_size / num_heads`; left unset, the layer is FLA's. As in HGRN,
`lower_bound` is a constructor argument.

### ABC

Code/model: [`abc.py`](./vollo_model_zoo/models/abc.py)
([FLA port](#fla-ports))

[ABC](https://arxiv.org/abs/2110.02488) (Attention with Bounded-memory Control)
is the predecessor of [Gated Slot Attention](#gated-slot-attention-gsa). Each
head writes into a fixed number of learned memory slots instead of a growing KV
cache. Two memories are chained: a key memory that the query reads through a
softmax over the slots, and a value memory that the resulting slot weights
read. How much of each token a slot takes is a softmax over time of the slot
logits.

FLA computes that softmax over time with a running `logaddexp`, which Vollo
does not support. The file instead holds the memories unnormalised, with a
running normaliser per slot, as an online softmax does. RoPE is carried as a
phasor state, as in [RetNet](#retnet-multi-scale-retention), so the file also
shows several states in one `Scan`.

### Gated Slot Attention (GSA)

Code/model: [`gsa.py`](./vollo_model_zoo/models/gsa.py)
([FLA port](#fla-ports))

[Gated Slot Attention](https://arxiv.org/abs/2409.07146) is built from two gated
linear-attention memories in series. Each head has a fixed number of memory
slots: a key memory maps keys to slots, a softmax over the slots picks which
slots to read, and a value memory maps those slots to values. Both memories
share one learned forget gate per slot. The softmax makes the read sharper than
plain linear attention while keeping a fixed-size state.

The file shows two recurrent states in one `Scan` and a softmax inside the
recurrence. It adds a `head_dim` argument to set the head width independently
of `hidden_size`; left unset, the layer is FLA's.

## FLA ports

[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(FLA) is a library of PyTorch layers for the linear-attention family: models
that replace softmax attention's growing KV cache with a fixed-size recurrent
state. The work and the state per token are constant in the sequence length,
which makes these models a natural fit for streaming on Vollo.

Each class keeps FLA's class name, arguments, defaults and parameter names, so
to load a trained FLA layer you construct the zoo layer with the same arguments
and load FLA's state dict as it is:

```python
model.load_state_dict(fla_layer.state_dict(), strict=True)
```

The ports often add two arguments of their own:

- `fp32` runs the state update inside `vollo_torch.Fp32Activations()`, so that
  rounding does not accumulate in the state over a long sequence. The sizes
  sweep both settings to show the cost.
- `head_partitions`, where the layer has heads, splits them into groups and
  pins each group to its own core with `vollo_torch.CorePartition`, as
  described for [Mamba-2](#mamba-2).

A few things to be aware of:

- The recurrence is a `vollo_torch.nn.Scan`. Where the state is a matrix, the
  output is read from it by a matrix multiply, which needs
  `allow_dynamic_weights=True`.
- FLA's default sizes are often too big for one core's memory, so the zoo's
  sizes use more, smaller heads. The constructor defaults are still FLA's, so
  pass your own layer's sizes.

## Other utilities

Alongside the primary `zoo` command, the tooling behind the benchmarks is in
[`benchmark/`](./benchmark). It is not installed with the zoo, so run it
from a checkout of this repo. Its dependencies are in the `benchmarks` group,
hence the `--group benchmarks`:

- To generate a JSON file containing all the model/configuration combinations
  in the zoo run:

  ```fish
  uv run --group benchmarks python -m benchmark.benchmark \
    --json_output ./benchmark/data/my-benchmark.json
  ```

  Left to itself it writes `./benchmark/data/vollo_<sdk>+zoo.<zoo>.json`, naming
  both the Vollo SDK it measured and the version of this repo that defined the
  models, since either one moves the numbers.

- To run the zoo on a Vollo card, install an extracted Vollo SDK's compiler
  into the zoo's environment once, from bash or zsh (which `setup.sh` needs):

  ```bash
  uv sync --group benchmarks
  source <sdk>/setup.sh
  uv pip install $VOLLO_SDK/python/*.whl
  ```

  then run with `--no-sync`, which keeps the SDK's compiler installed:

  ```bash
  uv run --no-sync zoo mlp --fpga                        # like `zoo mlp`, with the FPGA's latencies
  uv run --no-sync python -m benchmark.benchmark --fpga  # every model on the FPGA
  ```

  Both detect the FPGA's config, and refuse to run with any compiler but the
  SDK's.

- To build the [benchmark website](https://myrtlesoftware.github.io/vollo-model-zoo/),
  which plots every benchmark JSON file, both the VM's and the FPGAs' numbers,
  into `_site/` run:

  ```fish
  uv run --group benchmarks python -m benchmark.site ./benchmark/data/*.json
  ```

  then serve it at `http://localhost:8000`:

  ```fish
  uv run --no-sync python -m http.server -d _site
  ```

  `pages.yml` builds and deploys it on every merge that changes the data.
