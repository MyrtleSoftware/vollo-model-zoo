# Vollo Model Zoo Benchmarks (Vollo SDK 30.2.1, model zoo 0.9.0)

Compute latency for an approximately 1-million parameter model.

Note: These latencies are from a (near cycle-accurate) software model but without IO (non-negligible for some models)

## Configuration: V80LL

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.40 | 3.23 | fp32=False, hidden_size=512, num_heads=6, layers=1, head_dim=64 |
| wavenet | 2.42 | 2.57 | layers=4, blocks=1, hidden=198 |
| tcn | 1.05 | 1.45 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.33 | 3.76 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.13 | 2.13 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.71 | 0.72 | dim=576, hidden=448 |
| slp | 0.87 | 0.88 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.34 | 3.05 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| rwkv7 | 1.90 | 4.00 | fp32=False, hidden_size=512, head_dim=64, layers=1, key_dim=384 |
| rwkv6 | 1.42 | 3.65 | fp32=False, hidden_size=416, num_heads=6, expand_k=0.9230769230769231, expand_v=0.9230769230769231, layers=1 |
| rnnt | 1.27 | 1.45 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 6.63 | 6.63 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 0.95 | 1.03 | distance=11, hidden_size=256, soft=False |
| nano-llm | 2.75 | 3.59 | d_model=256, d_head=32, expand=1.5, n_layers=1, head_partitions=6, ffn_fp8=False |
| multiscale-retention | 1.16 | 3.02 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| moe | 0.88 | 0.88 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 8.25 | 8.25 | width_mult=0.42 |
| mlp-res-rms | 1.53 | 1.53 | dim=320, hidden=768, activation=relu |
| mlp | 1.26 | 1.26 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.63 | 3.37 | fp32=False, hidden_size=768, num_heads=6, head_dim=64, state_size=64, layers=1 |
| mamba1 | 2.85 | 3.38 | dim=384, state=12, layers=1 |
| lstm | 0.77 | 1.00 | layers=2, hidden_size=250 |
| linear-attn | 1.31 | 2.59 | fp32=False, hidden_size=640, expand_k=0.6, expand_v=0.6, num_heads=6, layers=1 |
| lightning-attn | 1.16 | 2.87 | fp32=False, hidden_size=512, num_attention_heads=6, head_dim=64, layers=1 |
| kda | 1.56 | 3.29 | fp32=False, hidden_size=576, num_heads=6, head_dim=64, layers=1 |
| hgrn2 | 1.28 | 3.00 | fp32=False, hidden_size=640, num_heads=6, layers=1, head_dim=64 |
| hgrn | 1.12 | 1.12 | fp32=False, hidden_size=512, layers=1 |
| gsa | 1.62 | 5.08 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, num_slots=64, layers=1 |
| gru | 0.77 | 1.03 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.32 | 2.99 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| gdn2 | 1.55 | 3.25 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, layers=1 |
| gated-deltaproduct | 1.78 | 3.82 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| gated-deltanet | 1.56 | 3.32 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| ffn-swiglu | 1.25 | 1.26 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.61 | 2.92 | fp32=False, hidden_size=640, num_heads=6, head_dim=64, layers=1 |
| cnn | 1.25 | 4.23 | layers=4, channels=64, kernel_size=64 |
| based | 1.62 | 6.26 | fp32=False, hidden_size=576, num_heads=18, layers=1 |
| alphaqubit | 9.85 | 9.86 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.58 | 4.46 | fp32=False, hidden_size=448, num_heads=6, expand_k=0.8571428571428571, expand_v=0.8571428571428571, num_slots=64, layers=1 |

## Configuration: V80

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.54 | 3.55 | fp32=False, hidden_size=512, num_heads=6, layers=1, head_dim=64 |
| wavenet | 2.66 | 2.83 | layers=4, blocks=1, hidden=198 |
| tcn | 1.16 | 1.60 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.66 | 4.13 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.34 | 2.34 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.78 | 0.79 | dim=576, hidden=448 |
| slp | 0.96 | 0.96 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.47 | 3.36 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| rwkv7 | 2.09 | 4.40 | fp32=False, hidden_size=512, head_dim=64, layers=1, key_dim=384 |
| rwkv6 | 1.56 | 4.01 | fp32=False, hidden_size=416, num_heads=6, expand_k=0.9230769230769231, expand_v=0.9230769230769231, layers=1 |
| rnnt | 1.40 | 1.60 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 7.29 | 7.30 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.04 | 1.14 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.03 | 3.95 | d_model=256, d_head=32, expand=1.5, n_layers=1, head_partitions=6, ffn_fp8=False |
| multiscale-retention | 1.28 | 3.33 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| moe | 0.97 | 0.97 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 9.07 | 9.08 | width_mult=0.42 |
| mlp-res-rms | 1.68 | 1.68 | dim=320, hidden=768, activation=relu |
| mlp | 1.39 | 1.39 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.79 | 3.71 | fp32=False, hidden_size=768, num_heads=6, head_dim=64, state_size=64, layers=1 |
| mamba1 | 3.14 | 3.72 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.10 | layers=2, hidden_size=250 |
| linear-attn | 1.44 | 2.85 | fp32=False, hidden_size=640, expand_k=0.6, expand_v=0.6, num_heads=6, layers=1 |
| lightning-attn | 1.27 | 3.16 | fp32=False, hidden_size=512, num_attention_heads=6, head_dim=64, layers=1 |
| kda | 1.71 | 3.62 | fp32=False, hidden_size=576, num_heads=6, head_dim=64, layers=1 |
| hgrn2 | 1.40 | 3.30 | fp32=False, hidden_size=640, num_heads=6, layers=1, head_dim=64 |
| hgrn | 1.23 | 1.24 | fp32=False, hidden_size=512, layers=1 |
| gsa | 1.78 | 5.59 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, num_slots=64, layers=1 |
| gru | 0.84 | 1.14 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.45 | 3.29 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| gdn2 | 1.70 | 3.58 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, layers=1 |
| gated-deltaproduct | 1.96 | 4.20 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| gated-deltanet | 1.72 | 3.65 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| ffn-swiglu | 1.38 | 1.38 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.77 | 3.21 | fp32=False, hidden_size=640, num_heads=6, head_dim=64, layers=1 |
| cnn | 1.38 | 4.66 | layers=4, channels=64, kernel_size=64 |
| based | 1.78 | 6.88 | fp32=False, hidden_size=576, num_heads=18, layers=1 |
| alphaqubit | 10.84 | 10.84 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.74 | 4.90 | fp32=False, hidden_size=448, num_heads=6, expand_k=0.8571428571428571, expand_v=0.8571428571428571, num_slots=64, layers=1 |

## Configuration: NT400D11

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.62 | 3.51 | fp32=False, hidden_size=512, num_heads=6, layers=1, head_dim=64 |
| wavenet | 2.93 | 3.07 | layers=4, blocks=1, hidden=198 |
| tcn | 1.22 | 1.65 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 4.08 | 4.44 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.65 | 2.66 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.75 | 0.75 | dim=576, hidden=448 |
| slp | 0.92 | 0.92 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.55 | 3.30 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| rwkv7 | 2.21 | 4.41 | fp32=False, hidden_size=512, head_dim=64, layers=1, key_dim=384 |
| rwkv6 | 1.62 | 4.13 | fp32=False, hidden_size=416, num_heads=6, expand_k=0.9230769230769231, expand_v=0.9230769230769231, layers=1 |
| rnnt | 1.38 | 1.57 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 15.93 | 15.93 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.11 | 1.20 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.35 | 4.22 | d_model=256, d_head=32, expand=1.5, n_layers=1, head_partitions=6, ffn_fp8=False |
| multiscale-retention | 1.29 | 3.23 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| moe | 1.17 | 1.18 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 10.23 | 10.30 | width_mult=0.42 |
| mlp-res-rms | 1.79 | 1.79 | dim=320, hidden=768, activation=relu |
| mlp | 1.47 | 1.47 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.85 | 3.64 | fp32=False, hidden_size=768, num_heads=6, head_dim=64, state_size=64, layers=1 |
| mamba1 | 3.15 | 3.70 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.09 | layers=2, hidden_size=250 |
| linear-attn | 1.47 | 2.80 | fp32=False, hidden_size=640, expand_k=0.6, expand_v=0.6, num_heads=6, layers=1 |
| lightning-attn | 1.32 | 3.09 | fp32=False, hidden_size=512, num_attention_heads=6, head_dim=64, layers=1 |
| kda | 1.83 | 3.60 | fp32=False, hidden_size=576, num_heads=6, head_dim=64, layers=1 |
| hgrn2 | 1.42 | 3.20 | fp32=False, hidden_size=640, num_heads=6, layers=1, head_dim=64 |
| hgrn | 1.22 | 1.22 | fp32=False, hidden_size=512, layers=1 |
| gru | 0.87 | 1.16 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.53 | 3.25 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| gdn2 | 1.78 | 3.53 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, layers=1 |
| gated-deltaproduct | 2.05 | 4.22 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| gated-deltanet | 1.82 | 3.62 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| ffn-swiglu | 1.43 | 1.43 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.89 | 3.23 | fp32=False, hidden_size=640, num_heads=6, head_dim=64, layers=1 |
| cnn | 1.52 | 3.00 | layers=4, channels=64, kernel_size=64 |
| based | 1.85 | 6.64 | fp32=False, hidden_size=576, num_heads=18, layers=1 |
| alphaqubit | 14.48 | 14.48 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.79 | 4.76 | fp32=False, hidden_size=448, num_heads=6, expand_k=0.8571428571428571, expand_v=0.8571428571428571, num_slots=64, layers=1 |

## Configuration: IA-840f

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.38 | 3.52 | fp32=False, hidden_size=512, num_heads=6, layers=1, head_dim=64 |
| wavenet | 2.48 | 2.54 | layers=4, blocks=1, hidden=198 |
| tcn | 1.02 | 1.62 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 3.99 | 4.73 | masked=True, partitions=3, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.10 | 2.10 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.57 | 0.57 | dim=576, hidden=448 |
| slp | 0.63 | 0.63 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.34 | 3.30 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| rwkv7 | 2.10 | 5.05 | fp32=False, hidden_size=512, head_dim=64, layers=1, key_dim=384 |
| rwkv6 | 1.71 | 4.25 | fp32=False, hidden_size=416, num_heads=6, expand_k=0.9230769230769231, expand_v=0.9230769230769231, layers=1 |
| rnnt | 1.25 | 1.26 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 5.07 | 5.08 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 0.93 | 0.93 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.16 | 4.04 | d_model=256, d_head=32, expand=1.5, n_layers=1, head_partitions=3, ffn_fp8=False |
| multiscale-retention | 1.13 | 3.28 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| moe | 0.69 | 0.70 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 9.68 | 9.77 | width_mult=0.42 |
| mlp-res-rms | 1.54 | 1.54 | dim=320, hidden=768, activation=relu |
| mlp | 1.35 | 1.35 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.64 | 3.41 | fp32=False, hidden_size=768, num_heads=6, head_dim=64, state_size=64, layers=1 |
| mamba1 | 2.38 | 2.81 | dim=384, state=12, layers=1 |
| lstm | 0.62 | 0.69 | layers=2, hidden_size=250 |
| linear-attn | 1.23 | 2.77 | fp32=False, hidden_size=640, expand_k=0.6, expand_v=0.6, num_heads=6, layers=1 |
| lightning-attn | 1.09 | 3.04 | fp32=False, hidden_size=512, num_attention_heads=6, head_dim=64, layers=1 |
| kda | 1.54 | 3.51 | fp32=False, hidden_size=576, num_heads=6, head_dim=64, layers=1 |
| hgrn2 | 1.13 | 3.08 | fp32=False, hidden_size=640, num_heads=6, layers=1, head_dim=64 |
| hgrn | 1.01 | 1.01 | fp32=False, hidden_size=512, layers=1 |
| gsa | 1.65 | 5.60 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, num_slots=64, layers=1 |
| gru | 0.66 | 0.87 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.31 | 3.24 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| gdn2 | 1.55 | 3.51 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, layers=1 |
| gated-deltaproduct | 1.64 | 4.21 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| gated-deltanet | 1.52 | 3.50 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| ffn-swiglu | 1.18 | 1.18 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.58 | 3.11 | fp32=False, hidden_size=640, num_heads=6, head_dim=64, layers=1 |
| cnn | 1.53 | 3.02 | layers=4, channels=64, kernel_size=64 |
| based | 1.82 | 7.81 | fp32=False, hidden_size=576, num_heads=18, layers=1 |
| alphaqubit | 10.07 | 10.08 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.54 | 5.17 | fp32=False, hidden_size=448, num_heads=6, expand_k=0.8571428571428571, expand_v=0.8571428571428571, num_slots=64, layers=1 |

## Configuration: IA-420f

| Model | Latency (us) | Latency contiguous (us)  | Metadata |
| ----- | ------------ | ------------------------ | -------- |
| yoco-gated-retention | 1.62 | 3.51 | fp32=False, hidden_size=512, num_heads=6, layers=1, head_dim=64 |
| wavenet | 2.93 | 3.07 | layers=4, blocks=1, hidden=198 |
| tcn | 1.22 | 1.65 | inputs=1, kernel=3, channels=[256, 256, 256] |
| swa | 4.08 | 4.44 | masked=True, partitions=6, dim=224, window=32, layers=2 |
| stateless-rnnt | 2.65 | 2.66 | prog=encoder, hidden=224, joint_hidden=288 |
| ssm | 0.75 | 0.75 | dim=576, hidden=448 |
| slp | 0.92 | 0.92 | input=1024, output=1024, activation=ReLU |
| simple-gla | 1.55 | 3.30 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| rwkv7 | 2.21 | 4.41 | fp32=False, hidden_size=512, head_dim=64, layers=1, key_dim=384 |
| rwkv6 | 1.62 | 4.13 | fp32=False, hidden_size=416, num_heads=6, expand_k=0.9230769230769231, expand_v=0.9230769230769231, layers=1 |
| rnnt | 1.38 | 1.57 | prog=encoder, hidden=224, joint_hidden=288 |
| resmlp | 15.93 | 15.93 | dim=160, patches=9, layers=5, activation=ReLU |
| qec-lstm | 1.11 | 1.20 | distance=11, hidden_size=256, soft=False |
| nano-llm | 3.35 | 4.22 | d_model=256, d_head=32, expand=1.5, n_layers=1, head_partitions=6, ffn_fp8=False |
| multiscale-retention | 1.29 | 3.23 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| moe | 1.17 | 1.18 | dim=192, hidden=640, n_experts=4 |
| mobilenet | 10.23 | 10.30 | width_mult=0.42 |
| mlp-res-rms | 1.79 | 1.79 | dim=320, hidden=768, activation=relu |
| mlp | 1.47 | 1.47 | layers=7, n_features=384, activation=ReLU |
| mamba2 | 1.85 | 3.64 | fp32=False, hidden_size=768, num_heads=6, head_dim=64, state_size=64, layers=1 |
| mamba1 | 3.15 | 3.70 | dim=384, state=12, layers=1 |
| lstm | 0.85 | 1.09 | layers=2, hidden_size=250 |
| linear-attn | 1.47 | 2.80 | fp32=False, hidden_size=640, expand_k=0.6, expand_v=0.6, num_heads=6, layers=1 |
| lightning-attn | 1.32 | 3.09 | fp32=False, hidden_size=512, num_attention_heads=6, head_dim=64, layers=1 |
| kda | 1.83 | 3.60 | fp32=False, hidden_size=576, num_heads=6, head_dim=64, layers=1 |
| hgrn2 | 1.42 | 3.20 | fp32=False, hidden_size=640, num_heads=6, layers=1, head_dim=64 |
| hgrn | 1.22 | 1.22 | fp32=False, hidden_size=512, layers=1 |
| gru | 0.87 | 1.16 | fp32=False, input=512, hidden=384, layers=1 |
| gla | 1.53 | 3.25 | fp32=False, hidden_size=512, expand_k=0.75, expand_v=0.75, num_heads=6, layers=1 |
| gdn2 | 1.78 | 3.53 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, layers=1 |
| gated-deltaproduct | 2.05 | 4.22 | fp32=False, hidden_size=384, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| gated-deltanet | 1.82 | 3.62 | fp32=False, hidden_size=512, num_heads=6, head_dim=64, expand_v=1, layers=1 |
| ffn-swiglu | 1.43 | 1.43 | dim=288, hidden=1152, activation=SwiGLU, fused=True |
| delta-net | 1.89 | 3.23 | fp32=False, hidden_size=640, num_heads=6, head_dim=64, layers=1 |
| cnn | 1.52 | 3.00 | layers=4, channels=64, kernel_size=64 |
| based | 1.85 | 6.64 | fp32=False, hidden_size=576, num_heads=18, layers=1 |
| alphaqubit | 14.48 | 14.48 | part=step, d=3, cycles=6, layers=3 |
| abc | 1.79 | 4.76 | fp32=False, hidden_size=448, num_heads=6, expand_k=0.8571428571428571, expand_v=0.8571428571428571, num_slots=64, layers=1 |

## Performance over time

Click to expand each plot:

<details>
<summary>abc_IA_420f</summary>

![abc_IA_420f](data/plots/abc_IA_420f.svg)

</details>

<details>
<summary>abc_IA_840f</summary>

![abc_IA_840f](data/plots/abc_IA_840f.svg)

</details>

<details>
<summary>abc_NT400D11</summary>

![abc_NT400D11](data/plots/abc_NT400D11.svg)

</details>

<details>
<summary>abc_V80LL</summary>

![abc_V80LL](data/plots/abc_V80LL.svg)

</details>

<details>
<summary>abc_V80</summary>

![abc_V80](data/plots/abc_V80.svg)

</details>

<details>
<summary>alphaqubit_IA_420f</summary>

![alphaqubit_IA_420f](data/plots/alphaqubit_IA_420f.svg)

</details>

<details>
<summary>alphaqubit_IA_840f</summary>

![alphaqubit_IA_840f](data/plots/alphaqubit_IA_840f.svg)

</details>

<details>
<summary>alphaqubit_NT400D11</summary>

![alphaqubit_NT400D11](data/plots/alphaqubit_NT400D11.svg)

</details>

<details>
<summary>alphaqubit_V80LL</summary>

![alphaqubit_V80LL](data/plots/alphaqubit_V80LL.svg)

</details>

<details>
<summary>alphaqubit_V80</summary>

![alphaqubit_V80](data/plots/alphaqubit_V80.svg)

</details>

<details>
<summary>based_IA_420f</summary>

![based_IA_420f](data/plots/based_IA_420f.svg)

</details>

<details>
<summary>based_IA_840f</summary>

![based_IA_840f](data/plots/based_IA_840f.svg)

</details>

<details>
<summary>based_NT400D11</summary>

![based_NT400D11](data/plots/based_NT400D11.svg)

</details>

<details>
<summary>based_V80LL</summary>

![based_V80LL](data/plots/based_V80LL.svg)

</details>

<details>
<summary>based_V80</summary>

![based_V80](data/plots/based_V80.svg)

</details>

<details>
<summary>cnn_IA_420f</summary>

![cnn_IA_420f](data/plots/cnn_IA_420f.svg)

</details>

<details>
<summary>cnn_IA_840f</summary>

![cnn_IA_840f](data/plots/cnn_IA_840f.svg)

</details>

<details>
<summary>cnn_NT400D11</summary>

![cnn_NT400D11](data/plots/cnn_NT400D11.svg)

</details>

<details>
<summary>cnn_V80LL</summary>

![cnn_V80LL](data/plots/cnn_V80LL.svg)

</details>

<details>
<summary>cnn_V80</summary>

![cnn_V80](data/plots/cnn_V80.svg)

</details>

<details>
<summary>delta_net_IA_420f</summary>

![delta_net_IA_420f](data/plots/delta_net_IA_420f.svg)

</details>

<details>
<summary>delta_net_IA_840f</summary>

![delta_net_IA_840f](data/plots/delta_net_IA_840f.svg)

</details>

<details>
<summary>delta_net_NT400D11</summary>

![delta_net_NT400D11](data/plots/delta_net_NT400D11.svg)

</details>

<details>
<summary>delta_net_V80LL</summary>

![delta_net_V80LL](data/plots/delta_net_V80LL.svg)

</details>

<details>
<summary>delta_net_V80</summary>

![delta_net_V80](data/plots/delta_net_V80.svg)

</details>

<details>
<summary>ffn_swiglu_IA_420f</summary>

![ffn_swiglu_IA_420f](data/plots/ffn_swiglu_IA_420f.svg)

</details>

<details>
<summary>ffn_swiglu_IA_840f</summary>

![ffn_swiglu_IA_840f](data/plots/ffn_swiglu_IA_840f.svg)

</details>

<details>
<summary>ffn_swiglu_NT400D11</summary>

![ffn_swiglu_NT400D11](data/plots/ffn_swiglu_NT400D11.svg)

</details>

<details>
<summary>ffn_swiglu_V80LL</summary>

![ffn_swiglu_V80LL](data/plots/ffn_swiglu_V80LL.svg)

</details>

<details>
<summary>ffn_swiglu_V80</summary>

![ffn_swiglu_V80](data/plots/ffn_swiglu_V80.svg)

</details>

<details>
<summary>gated_deltanet_IA_420f</summary>

![gated_deltanet_IA_420f](data/plots/gated_deltanet_IA_420f.svg)

</details>

<details>
<summary>gated_deltanet_IA_840f</summary>

![gated_deltanet_IA_840f](data/plots/gated_deltanet_IA_840f.svg)

</details>

<details>
<summary>gated_deltanet_NT400D11</summary>

![gated_deltanet_NT400D11](data/plots/gated_deltanet_NT400D11.svg)

</details>

<details>
<summary>gated_deltanet_V80LL</summary>

![gated_deltanet_V80LL](data/plots/gated_deltanet_V80LL.svg)

</details>

<details>
<summary>gated_deltanet_V80</summary>

![gated_deltanet_V80](data/plots/gated_deltanet_V80.svg)

</details>

<details>
<summary>gated_deltaproduct_IA_420f</summary>

![gated_deltaproduct_IA_420f](data/plots/gated_deltaproduct_IA_420f.svg)

</details>

<details>
<summary>gated_deltaproduct_IA_840f</summary>

![gated_deltaproduct_IA_840f](data/plots/gated_deltaproduct_IA_840f.svg)

</details>

<details>
<summary>gated_deltaproduct_NT400D11</summary>

![gated_deltaproduct_NT400D11](data/plots/gated_deltaproduct_NT400D11.svg)

</details>

<details>
<summary>gated_deltaproduct_V80LL</summary>

![gated_deltaproduct_V80LL](data/plots/gated_deltaproduct_V80LL.svg)

</details>

<details>
<summary>gated_deltaproduct_V80</summary>

![gated_deltaproduct_V80](data/plots/gated_deltaproduct_V80.svg)

</details>

<details>
<summary>gdn2_IA_420f</summary>

![gdn2_IA_420f](data/plots/gdn2_IA_420f.svg)

</details>

<details>
<summary>gdn2_IA_840f</summary>

![gdn2_IA_840f](data/plots/gdn2_IA_840f.svg)

</details>

<details>
<summary>gdn2_NT400D11</summary>

![gdn2_NT400D11](data/plots/gdn2_NT400D11.svg)

</details>

<details>
<summary>gdn2_V80LL</summary>

![gdn2_V80LL](data/plots/gdn2_V80LL.svg)

</details>

<details>
<summary>gdn2_V80</summary>

![gdn2_V80](data/plots/gdn2_V80.svg)

</details>

<details>
<summary>gla_IA_420f</summary>

![gla_IA_420f](data/plots/gla_IA_420f.svg)

</details>

<details>
<summary>gla_IA_840f</summary>

![gla_IA_840f](data/plots/gla_IA_840f.svg)

</details>

<details>
<summary>gla_NT400D11</summary>

![gla_NT400D11](data/plots/gla_NT400D11.svg)

</details>

<details>
<summary>gla_V80LL</summary>

![gla_V80LL](data/plots/gla_V80LL.svg)

</details>

<details>
<summary>gla_V80</summary>

![gla_V80](data/plots/gla_V80.svg)

</details>

<details>
<summary>gru_IA_420f</summary>

![gru_IA_420f](data/plots/gru_IA_420f.svg)

</details>

<details>
<summary>gru_IA_840f</summary>

![gru_IA_840f](data/plots/gru_IA_840f.svg)

</details>

<details>
<summary>gru_NT400D11</summary>

![gru_NT400D11](data/plots/gru_NT400D11.svg)

</details>

<details>
<summary>gru_V80LL</summary>

![gru_V80LL](data/plots/gru_V80LL.svg)

</details>

<details>
<summary>gru_V80</summary>

![gru_V80](data/plots/gru_V80.svg)

</details>

<details>
<summary>gsa_IA_840f</summary>

![gsa_IA_840f](data/plots/gsa_IA_840f.svg)

</details>

<details>
<summary>gsa_V80LL</summary>

![gsa_V80LL](data/plots/gsa_V80LL.svg)

</details>

<details>
<summary>gsa_V80</summary>

![gsa_V80](data/plots/gsa_V80.svg)

</details>

<details>
<summary>hgrn2_IA_420f</summary>

![hgrn2_IA_420f](data/plots/hgrn2_IA_420f.svg)

</details>

<details>
<summary>hgrn2_IA_840f</summary>

![hgrn2_IA_840f](data/plots/hgrn2_IA_840f.svg)

</details>

<details>
<summary>hgrn2_NT400D11</summary>

![hgrn2_NT400D11](data/plots/hgrn2_NT400D11.svg)

</details>

<details>
<summary>hgrn2_V80LL</summary>

![hgrn2_V80LL](data/plots/hgrn2_V80LL.svg)

</details>

<details>
<summary>hgrn2_V80</summary>

![hgrn2_V80](data/plots/hgrn2_V80.svg)

</details>

<details>
<summary>hgrn_IA_420f</summary>

![hgrn_IA_420f](data/plots/hgrn_IA_420f.svg)

</details>

<details>
<summary>hgrn_IA_840f</summary>

![hgrn_IA_840f](data/plots/hgrn_IA_840f.svg)

</details>

<details>
<summary>hgrn_NT400D11</summary>

![hgrn_NT400D11](data/plots/hgrn_NT400D11.svg)

</details>

<details>
<summary>hgrn_V80LL</summary>

![hgrn_V80LL](data/plots/hgrn_V80LL.svg)

</details>

<details>
<summary>hgrn_V80</summary>

![hgrn_V80](data/plots/hgrn_V80.svg)

</details>

<details>
<summary>kda_IA_420f</summary>

![kda_IA_420f](data/plots/kda_IA_420f.svg)

</details>

<details>
<summary>kda_IA_840f</summary>

![kda_IA_840f](data/plots/kda_IA_840f.svg)

</details>

<details>
<summary>kda_NT400D11</summary>

![kda_NT400D11](data/plots/kda_NT400D11.svg)

</details>

<details>
<summary>kda_V80LL</summary>

![kda_V80LL](data/plots/kda_V80LL.svg)

</details>

<details>
<summary>kda_V80</summary>

![kda_V80](data/plots/kda_V80.svg)

</details>

<details>
<summary>lightning_attn_IA_420f</summary>

![lightning_attn_IA_420f](data/plots/lightning_attn_IA_420f.svg)

</details>

<details>
<summary>lightning_attn_IA_840f</summary>

![lightning_attn_IA_840f](data/plots/lightning_attn_IA_840f.svg)

</details>

<details>
<summary>lightning_attn_NT400D11</summary>

![lightning_attn_NT400D11](data/plots/lightning_attn_NT400D11.svg)

</details>

<details>
<summary>lightning_attn_V80LL</summary>

![lightning_attn_V80LL](data/plots/lightning_attn_V80LL.svg)

</details>

<details>
<summary>lightning_attn_V80</summary>

![lightning_attn_V80](data/plots/lightning_attn_V80.svg)

</details>

<details>
<summary>linear_attn_IA_420f</summary>

![linear_attn_IA_420f](data/plots/linear_attn_IA_420f.svg)

</details>

<details>
<summary>linear_attn_IA_840f</summary>

![linear_attn_IA_840f](data/plots/linear_attn_IA_840f.svg)

</details>

<details>
<summary>linear_attn_NT400D11</summary>

![linear_attn_NT400D11](data/plots/linear_attn_NT400D11.svg)

</details>

<details>
<summary>linear_attn_V80LL</summary>

![linear_attn_V80LL](data/plots/linear_attn_V80LL.svg)

</details>

<details>
<summary>linear_attn_V80</summary>

![linear_attn_V80](data/plots/linear_attn_V80.svg)

</details>

<details>
<summary>lstm_IA_420f</summary>

![lstm_IA_420f](data/plots/lstm_IA_420f.svg)

</details>

<details>
<summary>lstm_IA_840f</summary>

![lstm_IA_840f](data/plots/lstm_IA_840f.svg)

</details>

<details>
<summary>lstm_NT400D11</summary>

![lstm_NT400D11](data/plots/lstm_NT400D11.svg)

</details>

<details>
<summary>lstm_V80LL</summary>

![lstm_V80LL](data/plots/lstm_V80LL.svg)

</details>

<details>
<summary>lstm_V80</summary>

![lstm_V80](data/plots/lstm_V80.svg)

</details>

<details>
<summary>mamba1_IA_420f</summary>

![mamba1_IA_420f](data/plots/mamba1_IA_420f.svg)

</details>

<details>
<summary>mamba1_IA_840f</summary>

![mamba1_IA_840f](data/plots/mamba1_IA_840f.svg)

</details>

<details>
<summary>mamba1_NT400D11</summary>

![mamba1_NT400D11](data/plots/mamba1_NT400D11.svg)

</details>

<details>
<summary>mamba1_V80LL</summary>

![mamba1_V80LL](data/plots/mamba1_V80LL.svg)

</details>

<details>
<summary>mamba1_V80</summary>

![mamba1_V80](data/plots/mamba1_V80.svg)

</details>

<details>
<summary>mamba2_IA_420f</summary>

![mamba2_IA_420f](data/plots/mamba2_IA_420f.svg)

</details>

<details>
<summary>mamba2_IA_840f</summary>

![mamba2_IA_840f](data/plots/mamba2_IA_840f.svg)

</details>

<details>
<summary>mamba2_NT400D11</summary>

![mamba2_NT400D11](data/plots/mamba2_NT400D11.svg)

</details>

<details>
<summary>mamba2_V80LL</summary>

![mamba2_V80LL](data/plots/mamba2_V80LL.svg)

</details>

<details>
<summary>mamba2_V80</summary>

![mamba2_V80](data/plots/mamba2_V80.svg)

</details>

<details>
<summary>mlp_IA_420f</summary>

![mlp_IA_420f](data/plots/mlp_IA_420f.svg)

</details>

<details>
<summary>mlp_IA_840f</summary>

![mlp_IA_840f](data/plots/mlp_IA_840f.svg)

</details>

<details>
<summary>mlp_NT400D11</summary>

![mlp_NT400D11](data/plots/mlp_NT400D11.svg)

</details>

<details>
<summary>mlp_res_rms_IA_420f</summary>

![mlp_res_rms_IA_420f](data/plots/mlp_res_rms_IA_420f.svg)

</details>

<details>
<summary>mlp_res_rms_IA_840f</summary>

![mlp_res_rms_IA_840f](data/plots/mlp_res_rms_IA_840f.svg)

</details>

<details>
<summary>mlp_res_rms_NT400D11</summary>

![mlp_res_rms_NT400D11](data/plots/mlp_res_rms_NT400D11.svg)

</details>

<details>
<summary>mlp_res_rms_V80LL</summary>

![mlp_res_rms_V80LL](data/plots/mlp_res_rms_V80LL.svg)

</details>

<details>
<summary>mlp_res_rms_V80</summary>

![mlp_res_rms_V80](data/plots/mlp_res_rms_V80.svg)

</details>

<details>
<summary>mlp_V80LL</summary>

![mlp_V80LL](data/plots/mlp_V80LL.svg)

</details>

<details>
<summary>mlp_V80</summary>

![mlp_V80](data/plots/mlp_V80.svg)

</details>

<details>
<summary>mobilenet_IA_420f</summary>

![mobilenet_IA_420f](data/plots/mobilenet_IA_420f.svg)

</details>

<details>
<summary>mobilenet_IA_840f</summary>

![mobilenet_IA_840f](data/plots/mobilenet_IA_840f.svg)

</details>

<details>
<summary>mobilenet_NT400D11</summary>

![mobilenet_NT400D11](data/plots/mobilenet_NT400D11.svg)

</details>

<details>
<summary>mobilenet_V80LL</summary>

![mobilenet_V80LL](data/plots/mobilenet_V80LL.svg)

</details>

<details>
<summary>mobilenet_V80</summary>

![mobilenet_V80](data/plots/mobilenet_V80.svg)

</details>

<details>
<summary>moe_IA_420f</summary>

![moe_IA_420f](data/plots/moe_IA_420f.svg)

</details>

<details>
<summary>moe_IA_840f</summary>

![moe_IA_840f](data/plots/moe_IA_840f.svg)

</details>

<details>
<summary>moe_NT400D11</summary>

![moe_NT400D11](data/plots/moe_NT400D11.svg)

</details>

<details>
<summary>moe_V80LL</summary>

![moe_V80LL](data/plots/moe_V80LL.svg)

</details>

<details>
<summary>moe_V80</summary>

![moe_V80](data/plots/moe_V80.svg)

</details>

<details>
<summary>multiscale_retention_IA_420f</summary>

![multiscale_retention_IA_420f](data/plots/multiscale_retention_IA_420f.svg)

</details>

<details>
<summary>multiscale_retention_IA_840f</summary>

![multiscale_retention_IA_840f](data/plots/multiscale_retention_IA_840f.svg)

</details>

<details>
<summary>multiscale_retention_NT400D11</summary>

![multiscale_retention_NT400D11](data/plots/multiscale_retention_NT400D11.svg)

</details>

<details>
<summary>multiscale_retention_V80LL</summary>

![multiscale_retention_V80LL](data/plots/multiscale_retention_V80LL.svg)

</details>

<details>
<summary>multiscale_retention_V80</summary>

![multiscale_retention_V80](data/plots/multiscale_retention_V80.svg)

</details>

<details>
<summary>nano_llm_IA_420f</summary>

![nano_llm_IA_420f](data/plots/nano_llm_IA_420f.svg)

</details>

<details>
<summary>nano_llm_IA_840f</summary>

![nano_llm_IA_840f](data/plots/nano_llm_IA_840f.svg)

</details>

<details>
<summary>nano_llm_NT400D11</summary>

![nano_llm_NT400D11](data/plots/nano_llm_NT400D11.svg)

</details>

<details>
<summary>nano_llm_V80LL</summary>

![nano_llm_V80LL](data/plots/nano_llm_V80LL.svg)

</details>

<details>
<summary>nano_llm_V80</summary>

![nano_llm_V80](data/plots/nano_llm_V80.svg)

</details>

<details>
<summary>qec_lstm_IA_420f</summary>

![qec_lstm_IA_420f](data/plots/qec_lstm_IA_420f.svg)

</details>

<details>
<summary>qec_lstm_IA_840f</summary>

![qec_lstm_IA_840f](data/plots/qec_lstm_IA_840f.svg)

</details>

<details>
<summary>qec_lstm_NT400D11</summary>

![qec_lstm_NT400D11](data/plots/qec_lstm_NT400D11.svg)

</details>

<details>
<summary>qec_lstm_V80LL</summary>

![qec_lstm_V80LL](data/plots/qec_lstm_V80LL.svg)

</details>

<details>
<summary>qec_lstm_V80</summary>

![qec_lstm_V80](data/plots/qec_lstm_V80.svg)

</details>

<details>
<summary>resmlp_IA_420f</summary>

![resmlp_IA_420f](data/plots/resmlp_IA_420f.svg)

</details>

<details>
<summary>resmlp_IA_840f</summary>

![resmlp_IA_840f](data/plots/resmlp_IA_840f.svg)

</details>

<details>
<summary>resmlp_NT400D11</summary>

![resmlp_NT400D11](data/plots/resmlp_NT400D11.svg)

</details>

<details>
<summary>resmlp_V80LL</summary>

![resmlp_V80LL](data/plots/resmlp_V80LL.svg)

</details>

<details>
<summary>resmlp_V80</summary>

![resmlp_V80](data/plots/resmlp_V80.svg)

</details>

<details>
<summary>rnnt_IA_420f</summary>

![rnnt_IA_420f](data/plots/rnnt_IA_420f.svg)

</details>

<details>
<summary>rnnt_IA_840f</summary>

![rnnt_IA_840f](data/plots/rnnt_IA_840f.svg)

</details>

<details>
<summary>rnnt_NT400D11</summary>

![rnnt_NT400D11](data/plots/rnnt_NT400D11.svg)

</details>

<details>
<summary>rnnt_V80LL</summary>

![rnnt_V80LL](data/plots/rnnt_V80LL.svg)

</details>

<details>
<summary>rnnt_V80</summary>

![rnnt_V80](data/plots/rnnt_V80.svg)

</details>

<details>
<summary>rwkv6_IA_420f</summary>

![rwkv6_IA_420f](data/plots/rwkv6_IA_420f.svg)

</details>

<details>
<summary>rwkv6_IA_840f</summary>

![rwkv6_IA_840f](data/plots/rwkv6_IA_840f.svg)

</details>

<details>
<summary>rwkv6_NT400D11</summary>

![rwkv6_NT400D11](data/plots/rwkv6_NT400D11.svg)

</details>

<details>
<summary>rwkv6_V80LL</summary>

![rwkv6_V80LL](data/plots/rwkv6_V80LL.svg)

</details>

<details>
<summary>rwkv6_V80</summary>

![rwkv6_V80](data/plots/rwkv6_V80.svg)

</details>

<details>
<summary>rwkv7_IA_420f</summary>

![rwkv7_IA_420f](data/plots/rwkv7_IA_420f.svg)

</details>

<details>
<summary>rwkv7_IA_840f</summary>

![rwkv7_IA_840f](data/plots/rwkv7_IA_840f.svg)

</details>

<details>
<summary>rwkv7_NT400D11</summary>

![rwkv7_NT400D11](data/plots/rwkv7_NT400D11.svg)

</details>

<details>
<summary>rwkv7_V80LL</summary>

![rwkv7_V80LL](data/plots/rwkv7_V80LL.svg)

</details>

<details>
<summary>rwkv7_V80</summary>

![rwkv7_V80](data/plots/rwkv7_V80.svg)

</details>

<details>
<summary>simple_gla_IA_420f</summary>

![simple_gla_IA_420f](data/plots/simple_gla_IA_420f.svg)

</details>

<details>
<summary>simple_gla_IA_840f</summary>

![simple_gla_IA_840f](data/plots/simple_gla_IA_840f.svg)

</details>

<details>
<summary>simple_gla_NT400D11</summary>

![simple_gla_NT400D11](data/plots/simple_gla_NT400D11.svg)

</details>

<details>
<summary>simple_gla_V80LL</summary>

![simple_gla_V80LL](data/plots/simple_gla_V80LL.svg)

</details>

<details>
<summary>simple_gla_V80</summary>

![simple_gla_V80](data/plots/simple_gla_V80.svg)

</details>

<details>
<summary>slp_IA_420f</summary>

![slp_IA_420f](data/plots/slp_IA_420f.svg)

</details>

<details>
<summary>slp_IA_840f</summary>

![slp_IA_840f](data/plots/slp_IA_840f.svg)

</details>

<details>
<summary>slp_NT400D11</summary>

![slp_NT400D11](data/plots/slp_NT400D11.svg)

</details>

<details>
<summary>slp_V80LL</summary>

![slp_V80LL](data/plots/slp_V80LL.svg)

</details>

<details>
<summary>slp_V80</summary>

![slp_V80](data/plots/slp_V80.svg)

</details>

<details>
<summary>ssm_IA_420f</summary>

![ssm_IA_420f](data/plots/ssm_IA_420f.svg)

</details>

<details>
<summary>ssm_IA_840f</summary>

![ssm_IA_840f](data/plots/ssm_IA_840f.svg)

</details>

<details>
<summary>ssm_NT400D11</summary>

![ssm_NT400D11](data/plots/ssm_NT400D11.svg)

</details>

<details>
<summary>ssm_V80LL</summary>

![ssm_V80LL](data/plots/ssm_V80LL.svg)

</details>

<details>
<summary>ssm_V80</summary>

![ssm_V80](data/plots/ssm_V80.svg)

</details>

<details>
<summary>stateless_rnnt_IA_420f</summary>

![stateless_rnnt_IA_420f](data/plots/stateless_rnnt_IA_420f.svg)

</details>

<details>
<summary>stateless_rnnt_IA_840f</summary>

![stateless_rnnt_IA_840f](data/plots/stateless_rnnt_IA_840f.svg)

</details>

<details>
<summary>stateless_rnnt_NT400D11</summary>

![stateless_rnnt_NT400D11](data/plots/stateless_rnnt_NT400D11.svg)

</details>

<details>
<summary>stateless_rnnt_V80LL</summary>

![stateless_rnnt_V80LL](data/plots/stateless_rnnt_V80LL.svg)

</details>

<details>
<summary>stateless_rnnt_V80</summary>

![stateless_rnnt_V80](data/plots/stateless_rnnt_V80.svg)

</details>

<details>
<summary>swa_IA_420f</summary>

![swa_IA_420f](data/plots/swa_IA_420f.svg)

</details>

<details>
<summary>swa_IA_840f</summary>

![swa_IA_840f](data/plots/swa_IA_840f.svg)

</details>

<details>
<summary>swa_NT400D11</summary>

![swa_NT400D11](data/plots/swa_NT400D11.svg)

</details>

<details>
<summary>swa_V80LL</summary>

![swa_V80LL](data/plots/swa_V80LL.svg)

</details>

<details>
<summary>swa_V80</summary>

![swa_V80](data/plots/swa_V80.svg)

</details>

<details>
<summary>tcn_IA_420f</summary>

![tcn_IA_420f](data/plots/tcn_IA_420f.svg)

</details>

<details>
<summary>tcn_IA_840f</summary>

![tcn_IA_840f](data/plots/tcn_IA_840f.svg)

</details>

<details>
<summary>tcn_NT400D11</summary>

![tcn_NT400D11](data/plots/tcn_NT400D11.svg)

</details>

<details>
<summary>tcn_V80LL</summary>

![tcn_V80LL](data/plots/tcn_V80LL.svg)

</details>

<details>
<summary>tcn_V80</summary>

![tcn_V80](data/plots/tcn_V80.svg)

</details>

<details>
<summary>wavenet_IA_420f</summary>

![wavenet_IA_420f](data/plots/wavenet_IA_420f.svg)

</details>

<details>
<summary>wavenet_IA_840f</summary>

![wavenet_IA_840f](data/plots/wavenet_IA_840f.svg)

</details>

<details>
<summary>wavenet_NT400D11</summary>

![wavenet_NT400D11](data/plots/wavenet_NT400D11.svg)

</details>

<details>
<summary>wavenet_V80LL</summary>

![wavenet_V80LL](data/plots/wavenet_V80LL.svg)

</details>

<details>
<summary>wavenet_V80</summary>

![wavenet_V80](data/plots/wavenet_V80.svg)

</details>

<details>
<summary>yoco_gated_retention_IA_420f</summary>

![yoco_gated_retention_IA_420f](data/plots/yoco_gated_retention_IA_420f.svg)

</details>

<details>
<summary>yoco_gated_retention_IA_840f</summary>

![yoco_gated_retention_IA_840f](data/plots/yoco_gated_retention_IA_840f.svg)

</details>

<details>
<summary>yoco_gated_retention_NT400D11</summary>

![yoco_gated_retention_NT400D11](data/plots/yoco_gated_retention_NT400D11.svg)

</details>

<details>
<summary>yoco_gated_retention_V80LL</summary>

![yoco_gated_retention_V80LL](data/plots/yoco_gated_retention_V80LL.svg)

</details>

<details>
<summary>yoco_gated_retention_V80</summary>

![yoco_gated_retention_V80](data/plots/yoco_gated_retention_V80.svg)

</details>
