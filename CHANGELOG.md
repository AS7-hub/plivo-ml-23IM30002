# Changelog

All notable changes to this project, ordered chronologically.

---

## [v2.0] — 2026-07-15 — Full Optimization

### Tokenizer (`tokenizer.py`)
- **NEW**: BPE tokenizer with byte-level fallback
- Trains 1792 merges from corpus subsample (500K bytes)
- Achieves ~2x compression on mixed English/Hindi text
- Saves merge table to `bpe_merges.json` (loaded relative to `__file__`)
- Guarantees lossless roundtrip for arbitrary UTF-8 input
- CLI for standalone training: `python tokenizer.py --data corpus.txt`

### Model (`model.py`)
- **CHANGED**: Architecture scaled to use full 2M parameter budget
  - 8 layers (was 4), 128 dims (was 160), 8 heads (was 4)
  - Context 512 tokens (was 128)
  - Vocab 2048 (was 256)
- **ADDED**: Weight tying between token embedding and output head
- **ADDED**: GPT-2 style initialization (std=0.02, residual scaling)
- **ADDED**: Embedding scaling by √d for training stability
- **ADDED**: Dropout regularization (default 0.1)
- **ADDED**: Comprehensive type hints and docstrings
- **ADDED**: Config.bias and Config.init_std fields

### Training (`train.py`)
- **CHANGED**: Optimizer from Adam to AdamW with weight decay
- **ADDED**: Cosine learning rate schedule with linear warmup
- **ADDED**: Gradient clipping (max_norm=1.0)
- **ADDED**: Gradient accumulation (default 8 micro-batches)
- **ADDED**: Separate weight decay for different parameter groups
- **ADDED**: GPT-3 style betas (0.9, 0.95)
- **ADDED**: Comprehensive logging (LR, best loss, ms/step)
- **ADDED**: Training metadata saved to checkpoint

### Documentation
- **NEW**: PROJECT_OVERVIEW.md — Full project description
- **NEW**: ARCHITECTURE.md — ASCII diagrams of model and training pipeline
- **NEW**: BASELINE_DIAGNOSIS.md — Analysis of all starter weaknesses
- **NEW**: RESEARCH_NOTES.md — Pre-implementation analysis of improvements
- **NEW**: RUNLOG.md — Experiment journal
- **NEW**: NOTES.md — Best config summary (10 sentences)
- **NEW**: CHANGELOG.md — This file
- **NEW**: README.md — GitHub-style project README

### Unchanged
- **evaluate.py** — Interface preserved exactly as provided
- **data/** — No modifications to training or evaluation data

---

## [v1.0] — Baseline (Starter Code)

Original starter code as provided:
- Byte-level tokenizer (vocab=256)
- 4-layer GPT (1.34M params, context=128)
- Adam optimizer with constant LR=3e-4
- Batch size 8, no gradient accumulation
- No weight tying, no dropout, no gradient clipping
- **Baseline dev bpb: 2.3718**
