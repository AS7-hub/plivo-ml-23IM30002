# Architecture

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        LLM Speedrun Pipeline                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  train_corpus │    │  tokenizer   │    │  bpe_merges  │              │
│  │    .txt       │───▶│    .py       │───▶│    .json     │              │
│  │  (7.3 MB)     │    │  (BPE train) │    │  (1792       │              │
│  └──────────────┘    └──────┬───────┘    │   merges)    │              │
│                             │            └──────┬───────┘              │
│                             │                   │                      │
│                             ▼                   │                      │
│                      ┌──────────────┐           │                      │
│                      │  train.py    │◀──────────┘                      │
│                      │  (AdamW +    │    tokenizer.load()              │
│                      │   Cosine LR) │                                  │
│                      └──────┬───────┘                                  │
│                             │                                          │
│                             ▼                                          │
│                      ┌──────────────┐                                  │
│                      │  model.py    │                                  │
│                      │  (GPT, 8     │                                  │
│                      │   layers)    │                                  │
│                      └──────┬───────┘                                  │
│                             │                                          │
│                             ▼                                          │
│                      ┌──────────────┐    ┌──────────────┐              │
│                      │  ckpt.pt     │───▶│  evaluate.py │              │
│                      │  (checkpoint)│    │  (bpb score) │              │
│                      └──────────────┘    └──────────────┘              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Model Architecture

```
Input Token IDs: [t₁, t₂, ..., tₜ]    (T ≤ 512, vocab ≤ 2048)
                    │
                    ▼
    ┌───────────────────────────────────────┐
    │         Token Embedding               │
    │    tok_emb(x) × √(n_embd=128)        │
    │    Shape: (B, T) → (B, T, 128)       │
    └───────────────┬───────────────────────┘
                    │
                    + ──── Positional Embedding (learned, 512 positions)
                    │
                    ▼
    ┌───────────────────────────────────────┐
    │           Dropout (0.1)               │
    └───────────────┬───────────────────────┘
                    │
                    ▼
    ╔═══════════════════════════════════════╗
    ║        Transformer Block ×8           ║
    ║                                       ║
    ║   ┌───────────────────────────────┐   ║
    ║   │  LayerNorm                    │   ║
    ║   └───────────────┬───────────────┘   ║
    ║                   │                   ║
    ║                   ▼                   ║
    ║   ┌───────────────────────────────┐   ║
    ║   │  Multi-Head Self-Attention    │   ║
    ║   │  8 heads × 16 dims = 128     │   ║
    ║   │  QKV projection (128→384)    │   ║
    ║   │  Causal mask                  │   ║
    ║   │  Output projection (128→128) │   ║
    ║   │  Scaled by 1/√(2×8) at init  │   ║
    ║   └───────────────┬───────────────┘   ║
    ║                   │                   ║
    ║            ───────+ (residual)        ║
    ║                   │                   ║
    ║   ┌───────────────────────────────┐   ║
    ║   │  LayerNorm                    │   ║
    ║   └───────────────┬───────────────┘   ║
    ║                   │                   ║
    ║                   ▼                   ║
    ║   ┌───────────────────────────────┐   ║
    ║   │  MLP (Feed-Forward)           │   ║
    ║   │  Linear(128→512) + GELU       │   ║
    ║   │  Linear(512→128) + Dropout    │   ║
    ║   │  Scaled by 1/√(2×8) at init  │   ║
    ║   └───────────────┬───────────────┘   ║
    ║                   │                   ║
    ║            ───────+ (residual)        ║
    ║                   │                   ║
    ╚═══════════════════╪═══════════════════╝
                        │
                        ▼
    ┌───────────────────────────────────────┐
    │         Final LayerNorm               │
    └───────────────┬───────────────────────┘
                    │
                    ▼
    ┌───────────────────────────────────────┐
    │    Output Head (weight-tied)           │
    │    Linear(128→2048, no bias)          │
    │    Shares weights with tok_emb        │
    └───────────────┬───────────────────────┘
                    │
                    ▼
    Logits: (B, T, 2048) → Cross-Entropy Loss
```

## Parameter Budget Breakdown

```
Component                     Parameters    % of Total
─────────────────────────────────────────────────────
Token Embedding (2048×128)     262,144       13.7%
Position Embedding (512×128)    65,536        3.4%
                                            ─────
Per Transformer Block:
  LN1 (weight + bias)             256
  Attn QKV (128→384 + bias)    49,536
  Attn Proj (128→128 + bias)   16,512
  LN2 (weight + bias)             256
  MLP FC1 (128→512 + bias)     66,048
  MLP FC2 (512→128 + bias)     65,664
  ────────────────────────────────────
  Per block subtotal:          198,272
  × 8 blocks:               1,586,176       82.8%
                                            ─────
Final LN (weight + bias)           256        0.0%
Output Head (tied)                   0        0.0%
─────────────────────────────────────────────────────
TOTAL                       ~1,914,112       100%
                            (within 2M cap)
```

## Training Flow

```
                    ┌─────────────┐
                    │  Corpus     │
                    │  (tokens)   │
                    └──────┬──────┘
                           │
               ┌───────────┼───────────┐
               │           │           │    × 8 micro-batches
               ▼           ▼           ▼    (gradient accumulation)
          ┌─────────┐ ┌─────────┐ ┌─────────┐
          │ Batch 1 │ │ Batch 2 │ │  ...  8  │
          │ (8,512) │ │ (8,512) │ │ (8,512)  │
          └────┬────┘ └────┬────┘ └────┬─────┘
               │           │           │
               ▼           ▼           ▼
          ┌─────────────────────────────────┐
          │   Forward + Loss + Backward     │
          │   (accumulate gradients)        │
          └────────────────┬────────────────┘
                           │
                           ▼
          ┌─────────────────────────────────┐
          │   Gradient Clipping (norm≤1.0)  │
          └────────────────┬────────────────┘
                           │
                           ▼
          ┌─────────────────────────────────┐
          │   AdamW Step                    │
          │   (cosine LR, weight decay 0.1) │
          └────────────────┬────────────────┘
                           │
                           ▼
                   One optimizer step
                   (repeat × 2000)
```

## Learning Rate Schedule

```
LR
 │
 6e-4 │          ╱‾‾‾‾‾‾╲
      │        ╱          ╲
      │      ╱              ╲
      │    ╱                  ╲
      │  ╱                      ╲
 6e-5 │╱                          ╲_________
      │
      └──────────────────────────────────────
      0    200              1800         2000
           ↑                              ↑
        warmup                         min_lr
        ends                           reached
```

## Dependency Graph

```
evaluate.py ──→ model.py (GPT, Config)
    │
    └──→ tokenizer.py (load)
              │
              └──→ bpe_merges.json

train.py ──→ model.py (GPT, Config)
    │
    └──→ tokenizer.py (load)
              │
              └──→ bpe_merges.json
```

## Evaluation Pipeline

```
Text File ──→ tokenizer.encode() ──→ Token IDs
                                        │
                                        ▼
                              ┌───────────────────┐
                              │  Sliding Window    │
                              │  stride = block/2  │
                              │  = 256 tokens      │
                              └────────┬──────────┘
                                       │
                              For each window:
                                       │
                                       ▼
                              ┌───────────────────┐
                              │  model(window)     │
                              │  → logits          │
                              └────────┬──────────┘
                                       │
                                       ▼
                              ┌───────────────────┐
                              │  log_softmax       │
                              │  → NLL per token   │
                              │  (skip scored)     │
                              └────────┬──────────┘
                                       │
                                       ▼
                              total_nll / log(2) / n_bytes
                              = bits per byte (bpb)
```
