# 🚀 LLM Speedrun: Training a GPT from Scratch

> Train the best possible language model in 2,000 steps with 2M parameters.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![CPU Only](https://img.shields.io/badge/hardware-CPU%20only-green.svg)]()

## Overview

This project optimizes a deliberately mediocre GPT language model training 
pipeline to achieve the lowest possible **bits per byte (bpb)** score on a 
mixed English + Hindi text corpus, within strict constraints:

| Constraint | Limit |
|:---|:---|
| Optimizer steps | ≤ 2,000 |
| Total parameters | ≤ 2,000,000 |
| Training data | `train_corpus.txt` only |
| Libraries | Pure PyTorch + NumPy + stdlib |
| Hardware | CPU only |

## Results

| Model | Parameters | Steps | Dev bpb |
|:---|---:|---:|---:|
| Baseline | 1,339,840 | 2,000 | 2.3718 |
| **Optimized (Sanity Test)** | 1,717,504 | 5 | 3.8243 |
| **Optimized (Final)** | 1,717,504 | 2,000 | *Training in progress* |

## Architecture

```
Optimized GPT (Pre-norm Transformer)
├── BPE Tokenizer (vocab=512, ~2.2x compression)
├── Token Embedding (512×128) + Positional (512×128)
├── Transformer ×8
│   ├── LayerNorm → Multi-Head Attention (8 heads) → Residual
│   └── LayerNorm → MLP (128→512→128, GELU) → Residual
├── Final LayerNorm
└── Output Head (weight-tied with embedding)
```

### Key Design Decisions

1. **BPE Tokenizer** (vocab=2048): Compresses Hindi from 3 bytes/char to 
   ~1-2 tokens/char, doubling effective context
2. **Weight Tying**: Saves 262K params → 2 extra transformer layers
3. **8 Layers at d=128**: Deeper > wider for representation learning
4. **512-token Context**: 4× baseline, covers full paragraphs
5. **Cosine LR + Warmup**: Standard GPT-2/3 training recipe
6. **GPT-2 Init with Residual Scaling**: Stable deep network training

## Quick Start

### Train the Tokenizer
```bash
cd starter
python tokenizer.py --data ../data/train_corpus.txt --vocab_size 2048
```

### Train the Model
```bash
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt
```

### Evaluate
```bash
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt
```

## Project Structure

```
llm_handout/
├── data/
│   ├── train_corpus.txt          # 7.3 MB training corpus (English + Hindi)
│   └── dev_eval.txt              # 155 KB held-out evaluation text
├── starter/
│   ├── model.py                  # GPT architecture (1.91M params)
│   ├── tokenizer.py              # BPE tokenizer (2048 vocab)
│   ├── train.py                  # Training script (AdamW + cosine LR)
│   ├── evaluate.py               # Official scorer (unchanged)
│   ├── bpe_merges.json           # Trained BPE merge table
│   └── ckpt.pt                   # Final checkpoint
├── runs/                         # Experiment checkpoints
├── RUNLOG.md                     # Experiment journal
├── NOTES.md                      # Best config summary
├── PROJECT_OVERVIEW.md           # Full project description
├── ARCHITECTURE.md               # Architecture diagrams
├── BASELINE_DIAGNOSIS.md         # Analysis of starter weaknesses
├── RESEARCH_NOTES.md             # Pre-implementation analysis
├── CHANGELOG.md                  # Version history
├── LESSONS_LEARNED.md            # Engineering insights
└── README.md                     # This file
```

## Technical Details

### Corpus

| Property | Value |
|:---|:---|
| Size | 7.3 MB (7,318,592 bytes) |
| Characters | 5,703,936 |
| Lines | 39,204 |
| Languages | English (86%), Hindi/Devanagari (14%) |
| Content | Wikipedia-style articles |

### Training Configuration

| Setting | Value |
|:---|:---|
| Optimizer | AdamW (β₁=0.9, β₂=0.95, ε=1e-8) |
| Peak LR | 6e-4 |
| Min LR | 6e-5 |
| Schedule | Cosine decay + 200-step linear warmup |
| Weight decay | 0.1 (excluding biases, LN, embeddings) |
| Gradient clipping | max_norm=1.0 |
| Micro-batch | 8 |
| Gradient accumulation | 8 |
| Effective batch | 64 |

### Model Configuration

| Setting | Value |
|:---|:---|
| Vocabulary | 512 (BPE) |
| Embedding dim | 128 |
| Attention heads | 8 (head dim = 16) |
| Layers | 8 |
| Context length | 512 |
| MLP expansion | 4× |
| Dropout | 0.1 |
| Weight tying | Yes |
| Init std | 0.02 |
| Residual scaling | 1/√(2×8) |

## Dependencies

- Python ≥ 3.10
- PyTorch ≥ 2.0
- NumPy (standard)

No other dependencies required. Everything runs on CPU.

## Future Work

- **SwiGLU activation**: Could improve MLP efficiency but costs more params
- **RoPE embeddings**: Better position encoding for variable-length inputs
- **Larger BPE vocab**: vocab=4096 with more layers could help
- **Curriculum learning**: Start with shorter sequences, increase during training
- **Sequence packing**: Pack multiple short documents into one sequence

## Limitations

- CPU-only training limits the speed of experimentation
- 2,000 step budget means the model sees limited data (with repetition)
- 2M parameter cap prevents scaling to larger architectures
- BPE training on subsample may miss rare patterns

## Documentation

| Document | Purpose |
|:---|:---|
| [RUNLOG.md](RUNLOG.md) | Experiment journal with all runs |
| [NOTES.md](NOTES.md) | Best config summary (10 sentences) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Model and pipeline diagrams |
| [BASELINE_DIAGNOSIS.md](BASELINE_DIAGNOSIS.md) | Starter code analysis |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | Optimization research |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | Full project description |

## License

This project is for educational and portfolio purposes.
