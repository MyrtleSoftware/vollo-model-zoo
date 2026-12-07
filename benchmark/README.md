# Vollo Model Zoo Benchmarks (Vollo SDK 30.2.1, model zoo 0.9.2)

Compute latency for an approximately 1-million parameter model.

Note: These latencies are from a (near cycle-accurate) software model but without IO (non-negligible for some models)

Every size of every model, over every version benchmarked, is plotted on the [benchmark website](https://myrtlesoftware.github.io/vollo-model-zoo/).

## Configuration: V80LL

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.40 | 3.23 | fp32=False, hidden=512, heads=6, layers=1, dh=64 |
| wavenet | 2.42 | 2.57 | layers=4, blocks=1, hidden=198 |
| tcn | 1.05 | 1.45 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.33 | 3.76 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.13 | 2.13 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.71 | 0.72 | dim=576, hidden=448 |
| slp | 0.87 | 0.88 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.34 | 3.05 | fp32=False, hidden=512, heads=6, layers=1 |
| rwkv7 | 1.90 | 4.00 | fp32=False, hidden=512, dh=64, layers=1, dk=384 |
| rwkv6 | 1.42 | 3.65 | fp32=False, hidden=416, heads=6, ek=0.923, ev=0.923, layers=1 |
| rnnt | 1.27 | 1.45 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 6.63 | 6.63 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 0.95 | 1.03 | distance=11, hidden_size=256, soft=False |
| nano-llm | 2.75 | 3.59 | fp32=False, hidden=256, expand=1.5 |
| multiscale-retention | 1.16 | 3.02 | fp32=False, hidden=512, heads=6, layers=1 |
| moe | 0.88 | 0.88 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 8.25 | 8.25 | width_mult=0.42 |
| mlp-res-rms | 1.53 | 1.53 | dim=320, hidden=768, activation=relu |
| mlp | 1.26 | 1.26 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.63 | 3.37 | fp32=False, hidden=768, heads=6, dh=64, layers=1 |
| mamba1 | 2.85 | 3.38 | dim=384, state=12, layers=1 |
| lstm | 0.77 | 1.00 | layers=2, hidden_size=250 |
| linear-attn | 1.31 | 2.59 | fp32=False, hidden=640, heads=6, layers=1 |
| lightning-attn | 1.16 | 2.87 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| kda | 1.56 | 3.29 | fp32=False, hidden=576, heads=6, dh=64, layers=1 |
| hgrn2 | 1.28 | 3.00 | fp32=False, hidden=640, heads=6, layers=1, dh=64 |
| hgrn | 1.12 | 1.12 | fp32=False, hidden=512, layers=1 |
| gsa | 1.62 | 5.08 | fp32=False, hidden=512, dh=64, layers=1 |
| gru | 0.77 | 1.03 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.32 | 2.99 | fp32=False, hidden=512, heads=6, layers=1 |
| gdn2 | 1.55 | 3.25 | fp32=False, hidden=384, heads=6, dh=64, layers=1 |
| gated-deltaproduct | 1.78 | 3.82 | fp32=False, hidden=384, dh=64, layers=1 |
| gated-deltanet | 1.56 | 3.32 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| ffn-swiglu | 1.25 | 1.26 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.61 | 2.92 | fp32=False, hidden=640, heads=6, dh=64, layers=1 |
| cnn | 1.25 | 4.23 | layers=4, channels=64, kernel_size=64 |
| based | 1.62 | 6.26 | fp32=False, hidden=576, heads=18, layers=1 |
| alphaqubit | 9.85 | 9.86 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.58 | 4.46 | fp32=False, hidden=448, ek=0.857, ev=0.857, layers=1 |

## Configuration: V80

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.54 | 3.55 | fp32=False, hidden=512, heads=6, layers=1, dh=64 |
| wavenet | 2.66 | 2.83 | layers=4, blocks=1, hidden=198 |
| tcn | 1.16 | 1.60 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.66 | 4.13 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.34 | 2.34 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.78 | 0.79 | dim=576, hidden=448 |
| slp | 0.96 | 0.96 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.47 | 3.36 | fp32=False, hidden=512, heads=6, layers=1 |
| rwkv7 | 2.09 | 4.40 | fp32=False, hidden=512, dh=64, layers=1, dk=384 |
| rwkv6 | 1.56 | 4.01 | fp32=False, hidden=416, heads=6, ek=0.923, ev=0.923, layers=1 |
| rnnt | 1.40 | 1.60 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 7.29 | 7.30 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.04 | 1.14 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.03 | 3.95 | fp32=False, hidden=256, expand=1.5 |
| multiscale-retention | 1.28 | 3.33 | fp32=False, hidden=512, heads=6, layers=1 |
| moe | 0.97 | 0.97 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 9.07 | 9.08 | width_mult=0.42 |
| mlp-res-rms | 1.68 | 1.68 | dim=320, hidden=768, activation=relu |
| mlp | 1.39 | 1.39 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.79 | 3.71 | fp32=False, hidden=768, heads=6, dh=64, layers=1 |
| mamba1 | 3.14 | 3.72 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.10 | layers=2, hidden_size=250 |
| linear-attn | 1.44 | 2.85 | fp32=False, hidden=640, heads=6, layers=1 |
| lightning-attn | 1.27 | 3.16 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| kda | 1.71 | 3.62 | fp32=False, hidden=576, heads=6, dh=64, layers=1 |
| hgrn2 | 1.40 | 3.30 | fp32=False, hidden=640, heads=6, layers=1, dh=64 |
| hgrn | 1.23 | 1.24 | fp32=False, hidden=512, layers=1 |
| gsa | 1.78 | 5.59 | fp32=False, hidden=512, dh=64, layers=1 |
| gru | 0.84 | 1.14 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.45 | 3.29 | fp32=False, hidden=512, heads=6, layers=1 |
| gdn2 | 1.70 | 3.58 | fp32=False, hidden=384, heads=6, dh=64, layers=1 |
| gated-deltaproduct | 1.96 | 4.20 | fp32=False, hidden=384, dh=64, layers=1 |
| gated-deltanet | 1.72 | 3.65 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| ffn-swiglu | 1.38 | 1.38 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.77 | 3.21 | fp32=False, hidden=640, heads=6, dh=64, layers=1 |
| cnn | 1.38 | 4.66 | layers=4, channels=64, kernel_size=64 |
| based | 1.78 | 6.88 | fp32=False, hidden=576, heads=18, layers=1 |
| alphaqubit | 10.84 | 10.84 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.74 | 4.90 | fp32=False, hidden=448, ek=0.857, ev=0.857, layers=1 |

## Configuration: NT400D11

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.62 | 3.51 | fp32=False, hidden=512, heads=6, layers=1, dh=64 |
| wavenet | 2.93 | 3.07 | layers=4, blocks=1, hidden=198 |
| tcn | 1.22 | 1.65 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 4.08 | 4.44 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.65 | 2.66 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.75 | 0.75 | dim=576, hidden=448 |
| slp | 0.92 | 0.92 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.55 | 3.30 | fp32=False, hidden=512, heads=6, layers=1 |
| rwkv7 | 2.21 | 4.41 | fp32=False, hidden=512, dh=64, layers=1, dk=384 |
| rwkv6 | 1.62 | 4.13 | fp32=False, hidden=416, heads=6, ek=0.923, ev=0.923, layers=1 |
| rnnt | 1.38 | 1.57 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 15.93 | 15.93 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.11 | 1.20 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.35 | 4.22 | fp32=False, hidden=256, expand=1.5 |
| multiscale-retention | 1.29 | 3.23 | fp32=False, hidden=512, heads=6, layers=1 |
| moe | 1.17 | 1.18 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 10.23 | 10.30 | width_mult=0.42 |
| mlp-res-rms | 1.79 | 1.79 | dim=320, hidden=768, activation=relu |
| mlp | 1.47 | 1.47 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.85 | 3.64 | fp32=False, hidden=768, heads=6, dh=64, layers=1 |
| mamba1 | 3.15 | 3.70 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.09 | layers=2, hidden_size=250 |
| linear-attn | 1.47 | 2.80 | fp32=False, hidden=640, heads=6, layers=1 |
| lightning-attn | 1.32 | 3.09 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| kda | 1.83 | 3.60 | fp32=False, hidden=576, heads=6, dh=64, layers=1 |
| hgrn2 | 1.42 | 3.20 | fp32=False, hidden=640, heads=6, layers=1, dh=64 |
| hgrn | 1.22 | 1.22 | fp32=False, hidden=512, layers=1 |
| gru | 0.87 | 1.16 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.53 | 3.25 | fp32=False, hidden=512, heads=6, layers=1 |
| gdn2 | 1.78 | 3.53 | fp32=False, hidden=384, heads=6, dh=64, layers=1 |
| gated-deltaproduct | 2.05 | 4.22 | fp32=False, hidden=384, dh=64, layers=1 |
| gated-deltanet | 1.82 | 3.62 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| ffn-swiglu | 1.43 | 1.43 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.89 | 3.23 | fp32=False, hidden=640, heads=6, dh=64, layers=1 |
| cnn | 1.52 | 3.00 | layers=4, channels=64, kernel_size=64 |
| based | 1.85 | 6.64 | fp32=False, hidden=576, heads=18, layers=1 |
| alphaqubit | 14.48 | 14.48 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.79 | 4.76 | fp32=False, hidden=448, ek=0.857, ev=0.857, layers=1 |

## Configuration: IA-840f

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.38 | 3.52 | fp32=False, hidden=512, heads=6, layers=1, dh=64 |
| wavenet | 2.48 | 2.54 | layers=4, blocks=1, hidden=198 |
| tcn | 1.02 | 1.62 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.99 | 4.73 | masked=True, partitions=3, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.10 | 2.10 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.57 | 0.57 | dim=576, hidden=448 |
| slp | 0.63 | 0.63 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.34 | 3.30 | fp32=False, hidden=512, heads=6, layers=1 |
| rwkv7 | 2.10 | 5.05 | fp32=False, hidden=512, dh=64, layers=1, dk=384 |
| rwkv6 | 1.71 | 4.25 | fp32=False, hidden=416, heads=6, ek=0.923, ev=0.923, layers=1 |
| rnnt | 1.25 | 1.26 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 5.07 | 5.08 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 0.93 | 0.93 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.16 | 4.04 | fp32=False, hidden=256, expand=1.5 |
| multiscale-retention | 1.13 | 3.28 | fp32=False, hidden=512, heads=6, layers=1 |
| moe | 0.69 | 0.70 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 9.68 | 9.77 | width_mult=0.42 |
| mlp-res-rms | 1.54 | 1.54 | dim=320, hidden=768, activation=relu |
| mlp | 1.35 | 1.35 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.64 | 3.41 | fp32=False, hidden=768, heads=6, dh=64, layers=1 |
| mamba1 | 2.38 | 2.81 | dim=384, state=12, layers=1 |
| lstm | 0.62 | 0.69 | layers=2, hidden_size=250 |
| linear-attn | 1.23 | 2.77 | fp32=False, hidden=640, heads=6, layers=1 |
| lightning-attn | 1.09 | 3.04 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| kda | 1.54 | 3.51 | fp32=False, hidden=576, heads=6, dh=64, layers=1 |
| hgrn2 | 1.13 | 3.08 | fp32=False, hidden=640, heads=6, layers=1, dh=64 |
| hgrn | 1.01 | 1.01 | fp32=False, hidden=512, layers=1 |
| gsa | 1.65 | 5.60 | fp32=False, hidden=512, dh=64, layers=1 |
| gru | 0.66 | 0.87 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.31 | 3.24 | fp32=False, hidden=512, heads=6, layers=1 |
| gdn2 | 1.55 | 3.51 | fp32=False, hidden=384, heads=6, dh=64, layers=1 |
| gated-deltaproduct | 1.64 | 4.21 | fp32=False, hidden=384, dh=64, layers=1 |
| gated-deltanet | 1.52 | 3.50 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| ffn-swiglu | 1.18 | 1.18 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.58 | 3.11 | fp32=False, hidden=640, heads=6, dh=64, layers=1 |
| cnn | 1.53 | 3.02 | layers=4, channels=64, kernel_size=64 |
| based | 1.82 | 7.81 | fp32=False, hidden=576, heads=18, layers=1 |
| alphaqubit | 10.07 | 10.08 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.54 | 5.17 | fp32=False, hidden=448, ek=0.857, ev=0.857, layers=1 |

## Configuration: IA-420f

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.62 | 3.51 | fp32=False, hidden=512, heads=6, layers=1, dh=64 |
| wavenet | 2.93 | 3.07 | layers=4, blocks=1, hidden=198 |
| tcn | 1.22 | 1.65 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 4.08 | 4.44 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.65 | 2.66 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.75 | 0.75 | dim=576, hidden=448 |
| slp | 0.92 | 0.92 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.55 | 3.30 | fp32=False, hidden=512, heads=6, layers=1 |
| rwkv7 | 2.21 | 4.41 | fp32=False, hidden=512, dh=64, layers=1, dk=384 |
| rwkv6 | 1.62 | 4.13 | fp32=False, hidden=416, heads=6, ek=0.923, ev=0.923, layers=1 |
| rnnt | 1.38 | 1.57 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 15.93 | 15.93 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.11 | 1.20 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.35 | 4.22 | fp32=False, hidden=256, expand=1.5 |
| multiscale-retention | 1.29 | 3.23 | fp32=False, hidden=512, heads=6, layers=1 |
| moe | 1.17 | 1.18 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 10.23 | 10.30 | width_mult=0.42 |
| mlp-res-rms | 1.79 | 1.79 | dim=320, hidden=768, activation=relu |
| mlp | 1.47 | 1.47 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.85 | 3.64 | fp32=False, hidden=768, heads=6, dh=64, layers=1 |
| mamba1 | 3.15 | 3.70 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.09 | layers=2, hidden_size=250 |
| linear-attn | 1.47 | 2.80 | fp32=False, hidden=640, heads=6, layers=1 |
| lightning-attn | 1.32 | 3.09 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| kda | 1.83 | 3.60 | fp32=False, hidden=576, heads=6, dh=64, layers=1 |
| hgrn2 | 1.42 | 3.20 | fp32=False, hidden=640, heads=6, layers=1, dh=64 |
| hgrn | 1.22 | 1.22 | fp32=False, hidden=512, layers=1 |
| gru | 0.87 | 1.16 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.53 | 3.25 | fp32=False, hidden=512, heads=6, layers=1 |
| gdn2 | 1.78 | 3.53 | fp32=False, hidden=384, heads=6, dh=64, layers=1 |
| gated-deltaproduct | 2.05 | 4.22 | fp32=False, hidden=384, dh=64, layers=1 |
| gated-deltanet | 1.82 | 3.62 | fp32=False, hidden=512, heads=6, dh=64, layers=1 |
| ffn-swiglu | 1.43 | 1.43 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.89 | 3.23 | fp32=False, hidden=640, heads=6, dh=64, layers=1 |
| cnn | 1.52 | 3.00 | layers=4, channels=64, kernel_size=64 |
| based | 1.85 | 6.64 | fp32=False, hidden=576, heads=18, layers=1 |
| alphaqubit | 14.48 | 14.48 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.79 | 4.76 | fp32=False, hidden=448, ek=0.857, ev=0.857, layers=1 |
