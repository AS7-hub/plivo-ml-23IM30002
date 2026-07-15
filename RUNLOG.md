# Run Log

Experiment journal documenting every training run with hypothesis, changes, 
results, and conclusions.

---

## Run 0: Baseline (Unmodified Starter)

**Timestamp**: 2026-07-15T15:01

**Configuration**:
| Setting | Value |
|---|---|
| Tokenizer | Byte-level (vocab=256) |
| Model | 4 layers, 4 heads, d=160, block=128 |
| Parameters | 1,339,840 |
| Optimizer | Adam, lr=3e-4 (constant) |
| Batch size | 8 |
| Grad accumulation | 1 |
| Dropout | 0.0 |
| Weight tying | No |
| Gradient clipping | No |
| Steps | 2000 |

**Hypothesis**: Establish baseline performance for comparison.

**Expected outcome**: ~2.0-2.5 bpb (mediocre by design)

**Results**:
| Metric | Value |
|---|---|
| Final training loss | 1.7315 |
| Dev bpb | **2.3718** |
| Training time | 105s |
| ms/step | 52 |

**Conclusion**: Baseline achieves 2.37 bpb. The loss was still decreasing at step 
2000 (1.73), suggesting the model could improve with better optimization. Key 
issues: short context (128), byte tokenizer (no compression), underutilized 
parameter budget (only 1.34M/2M), no LR schedule.

---

## Run 1: Quick Sanity Test (5 Steps)

**Timestamp**: 2026-07-15T15:29

**Configuration**:
| Setting | Value |
|---|---|
| Tokenizer | BPE (vocab=512) |
| Model | 8 layers, 8 heads, d=128, block=512 |
| Parameters | 1,717,504 |
| Optimizer | AdamW (β=0.9,0.95), wd=0.1 |
| Peak LR | 6e-4 |
| Min LR | 6e-5 |
| Schedule | Cosine + 200 step warmup |
| Batch size | 8 × 8 accum = 64 effective |
| Dropout | 0.1 |
| Weight tying | Yes |
| Gradient clipping | max_norm=1.0 |
| Init | GPT-2 (std=0.02, residual scaling) |
| Steps | 5 |

**Hypothesis**: Ensure the full pipeline (data chunking, architecture, model logic) works end-to-end before committing to the full long run.

**Expected outcome**: Very high bpb (since the model has only seen 5 steps).

**Results**:
| Metric | Value |
|---|---|
| Final training loss | 6.2191 |
| Dev bpb | **3.8243** |
| Training time | 112s (1.9 min) |
| ms/step | ~22,000 |

**Conclusion**: The pipeline is fully functional! Encoding 7.3MB text takes ~90 seconds via chunking. The model parameter budget is well within the 2M limit (1.7M). Checkpoint loading and evaluation work smoothly. The long 22s step time is expected due to the 8x gradient accumulation on CPU, making effective batch size 64.

---

## Run 2: Full Optimization (BPE + Architecture + Training)

**Timestamp**: 2026-07-15T15:30

**Configuration**: Same as Run 1, but running for the full 2,000 steps.

**Hypothesis**: Combined optimizations (BPE tokenizer, larger architecture, proper training) should dramatically improve bpb over the baseline's 2.3718.

**Expected outcome**: ~1.0-1.5 bpb (target)

**Results**: *[Training in progress]*

**Conclusion**: *[Training in progress]*
