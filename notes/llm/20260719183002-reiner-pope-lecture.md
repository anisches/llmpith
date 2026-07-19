---
id: 20260719183002
title: Reiner Pope — the math behind LLM training and serving
topic: llm
type: literature
tags: [reiner-pope, performance, roofline, matx]
created: 2026-07-19
source: https://www.dwarkesh.com/p/reiner-pope
---

## Summary

Reiner Pope (CEO of MatX, ex-Google TPU) lays out the performance math that governs LLM training and inference. The core insight: system performance = max(compute time, memory time). This seems simple but most engineers don't use it rigorously.

### Key claims

1. **Hardware constant F/BW ≈ 300** — this ratio determines whether you're compute or memory bound
2. **Optimal batch ≈ 300 × sparsity_ratio** for MoE models
3. **20ms HBM rule** — reading all of HBM capacity ≈ 15-20ms, setting a latency floor
4. **Cost per token = compute cost + amortized weight fetch + KV fetch**

## Connections

- This is the primary source for the "Reiner analysis" framework used in [[20260719183001-flops-reiner-analysis]]
- Extends the roofline model (Williams, Waterman & Patterson 2009) to transformer-specific memory traffic
- Contradicts naive "FLOPs only" performance analysis

## Source
- Podcast: https://www.dwarkesh.com/p/reiner-pope
- Vlad Feinberg commentary: https://vladfeinberg.com/
