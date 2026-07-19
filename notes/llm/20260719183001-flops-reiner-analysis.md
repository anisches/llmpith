---
id: 20260719183001
title: FLOPS — definition, etymology, and the Reiner analysis framework
topic: llm
type: permanent
tags: [flops, reiner-analysis, performance, hardware, roofline, measurement]
created: 2026-07-19
---

## Idea

**FLOPS** (Floating Point Operations Per Second) is the fundamental unit of compute performance. In deep learning, understanding FLOPS — how it's measured, calculated, and where it gets bottlenecked — is the first systems-level skill. The **Reiner analysis** framework turns this into a roofline performance model: system time = max(t_compute, t_memory), where the hardware constant F/BW ≈ 300 sets the optimal batch.

## Why it matters

This is Stage 0 / Stage 6 of the wizard path. Before you can optimize kernels, profile matmuls, or understand scaling laws, you need to own FLOPS — what it is, where it comes from, and why "FLOPs only" is never the right bottleneck to report.

## Etymology

- **Coined** by **David Kuck** in 1974 to replace MIPS for supercomputer benchmarking
- **Acronym**: Floating Point Operations Per Second
- **Distinction**: *FLOPS* (uppercase S) = rate (ops/sec). *FLOPs* (lowercase s) = total operation count. Deep learning papers usually mean total FLOPs count.

### SI scale

| Unit | Value | Example |
|------|-------|---------|
| kFLOPS | 10³ | 8086 CPU |
| MFLOPS | 10⁶ | 486 CPU |
| GFLOPS | 10⁹ | Smartphone GPU |
| TFLOPS | 10¹² | Desktop GPU (RTX 4090: 82.6 TFLOPS FP32) |
| PFLOPS | 10¹⁵ | Modern supercomputer node |
| EFLOPS | 10¹⁸ | Frontier (first exascale, ~1.2 EFLOPS) |
| ZFLOPS | 10²¹ | Future ~2030 systems |

## How it's calculated in deep learning

### Forward pass (1 token)
```
FLOPs_per_token ≈ 2 × N
```
where N = model parameters. Each parameter does one multiply-add (2 FLOPs).

### Training total
```
Training Compute (FLOPs) ≈ 6 × N × D
```
Forward (1×) + backward (2×) = 3× per token, times N parameters, times D tokens. This is the **Kaplan/Chinchilla scaling law formula**.

### Per transformer layer (dense)
- **Attention**: ≈ 4 × d_model² + 4 × d_model × seq_len
- **FFN**: ≈ 6 × d_model × d_ff  (or 8× for SwiGLU)
- **Total per layer**: sum of both

### Inference
```
Inference FLOPs_per_token ≈ 2 × N_active
```
N_active = all params for dense, active experts only for MoE.

## Reiner Analysis framework 🔑 — *Reiner-style performance analysis*

### Origin
**Reiner Pope** (CEO MatX, ex-Google TPU architect, PaLM co-author) laid out the framework in a Dwarkesh Patel podcast (Apr 2026). **Vlad Feinberg**'s essay "How to Land a Frontier Lab Job" codified it as the essential skill for kernel/systems work.

### Core equation
```
Time_per_pass = max(t_compute, t_memory)
```
- **t_compute = B × N_active / F** (compute time)
- **t_memory = N_total / BW** (memory/weight-fetch time)
- B = batch size, F = chip FLOPs, BW = memory bandwidth

### The hardware constant
```
F / BW ≈ 300
```
This means: optimal batch size ≈ 300 × (N_total / N_active). For dense models: B ≈ 300 tokens. For MoE sparsity S=32: B ≈ 9600.

### The 20ms rule
Reading all of HBM takes ≈ 15-20ms regardless of GPU generation — this is the latency floor.

### Roofline model
```
Attainable FLOPs/s = min(Peak FLOPs/s, Arithmetic_Intensity × Memory_BW)
```
- **Compute-bound** (high arithmetic intensity): limited by FLOPs
- **Memory-bound** (low arithmetic intensity): limited by bandwidth
- **Ridge point**: where they meet — the optimal operating regime

### MFU (Model FLOPs Utilization)
```
MFU = Actual_FLOPs/s / Peak_FLOPs/s
```
Typical large-scale training: 30-60%.

## Connections
- [[20260719183000-llmpith-moc]] — entry point in llmpith MOC
- Next note: hardware mental model / matmul microbench — separate permanent note

## Source
- Wikipedia: [FLOPS](https://en.wikipedia.org/wiki/Floating_point_operations_per_second)
- Dwarkesh + Reiner Pope: [The math behind how LLMs are trained and served](https://www.dwarkesh.com/p/reiner-pope)
- Vlad Feinberg: [How to Land a Frontier Lab Job](https://vladfeinberg.com/)
- Epoch AI: [Estimating training compute](https://epoch.ai/publications/estimating-training-compute)
- Kaplan et al.: [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
