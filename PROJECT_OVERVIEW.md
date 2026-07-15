# Project Overview

## Summary

This project optimizes a deliberately mediocre GPT language model training pipeline 
to achieve the best possible bits-per-byte (bpb) score on a mixed English + Hindi 
text corpus, within strict constraints:

| Constraint | Limit |
|---|---|
| Optimizer steps | ≤ 2,000 |
| Parameters | ≤ 2,000,000 |
| Training data | `data/train_corpus.txt` only |
| Libraries | PyTorch + NumPy + stdlib |
| Hardware | CPU only |

## Repository Structure

```
llm_handout/
├── data/
│   ├── train_corpus.txt       # 7.3 MB mixed English + Hindi training data
│   └── dev_eval.txt           # 155 KB held-out evaluation text
├── starter/                   # Working directory
│   ├── model.py               # GPT model architecture
│   ├── tokenizer.py           # BPE tokenizer (byte-level fallback)
│   ├── train.py               # Training script
│   ├── evaluate.py            # Official scorer (do not modify interface)
│   ├── bpe_merges.json        # Trained BPE merge table
│   └── ckpt.pt                # Final checkpoint
├── runs/                      # Experiment logs
├── RUNLOG.md                  # Experiment journal
├── NOTES.md                   # Best config summary
├── SUMMARY.html               # Comprehensive HTML summary
└── README.md                  # This file
```

## Corpus Analysis

The training corpus is a ~7.3 MB file containing Wikipedia-style articles in 
English and Hindi (Devanagari script):

| Metric | Value |
|---|---|
| Total bytes | 7,318,592 |
| Total characters | 5,703,936 |
| Total lines | 39,204 |
| English fraction | 85.8% (by chars) |
| Hindi (Devanagari) fraction | 14.1% (by chars) |
| Hindi byte overhead | ~2.4 MB (3 bytes per Devanagari char) |
| Unique byte values | 197 / 256 |

**Key insight**: Devanagari characters require 3 UTF-8 bytes each. The baseline 
byte-level tokenizer treats each byte as a separate token, making Hindi text 
~2.6x longer than English in token count. BPE compression is critical.

## Model Architecture

**Optimized GPT** (Pre-norm Transformer):

```
Input tokens → Token Embedding (×√d) + Positional Embedding → Dropout
    → [Block × 8]
        → LayerNorm → Multi-Head Self-Attention (causal) → Residual Add
        → LayerNorm → MLP (GELU, 4× expansion) → Residual Add
    → Final LayerNorm → Output Head (weight-tied with token embedding)
    → Cross-Entropy Loss
```

| Hyperparameter | Value |
|---|---|
| Vocabulary size | 2,048 (BPE) |
| Embedding dim | 128 |
| Attention heads | 8 (head dim = 16) |
| Layers | 8 |
| Context length | 512 tokens |
| MLP expansion | 4× |
| Dropout | 0.1 |
| Weight tying | Yes |
| Total parameters | ~1.9M |

## Tokenizer

**Byte-Pair Encoding (BPE)** trained on the corpus:

- Base vocabulary: 256 (raw bytes, guaranteed fallback)
- Merge tokens: 1,792 additional tokens from BPE training
- Total vocabulary: 2,048
- Compression: ~2× (7.3M bytes → ~3.5M tokens)
- Lossless: `decode(encode(text)) == text` for any UTF-8 input

## Training Configuration

| Setting | Value |
|---|---|
| Optimizer | AdamW (β₁=0.9, β₂=0.95) |
| Peak learning rate | 6e-4 |
| Min learning rate | 6e-5 |
| Schedule | Cosine decay with linear warmup |
| Warmup steps | 200 |
| Weight decay | 0.1 |
| Gradient clipping | max_norm=1.0 |
| Micro-batch size | 8 |
| Gradient accumulation | 8 |
| Effective batch size | 64 |
| Total optimizer steps | 2,000 |

## Evaluation

The model is scored using **bits per byte (bpb)** — the average number of bits 
needed to encode each byte of the original text. Lower is better.

```bash
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt
```

The scorer uses a sliding window with 50% overlap for context carry-over.

## Key Design Decisions

1. **BPE tokenizer**: Compresses Hindi text from 3 bytes/char to ~1-2 tokens/char, 
   dramatically improving effective context length
2. **Weight tying**: Saves 262K parameters, allowing deeper architecture
3. **8 layers at d=128**: Deeper network with moderate width — better for 
   representation learning than wider/shallower
4. **Cosine LR with warmup**: Standard modern practice, prevents early divergence
5. **Gradient accumulation**: CPU-friendly way to increase effective batch size
6. **GPT-2 initialization**: Proper residual scaling prevents signal explosion
