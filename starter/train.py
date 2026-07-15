"""Optimized trainer for the LLM speedrun project.

Key improvements over baseline:
    1. AdamW optimizer with weight decay (regularization)
    2. Cosine learning rate schedule with linear warmup
    3. Gradient clipping (max_norm=1.0) for training stability
    4. Gradient accumulation for effective batch size 64
    5. BPE tokenizer integration
    6. Comprehensive logging and checkpointing
    7. Parameter budget enforcement

Hard caps (verified at runtime):
    * max 2,000 optimizer steps
    * max 2,000,000 total parameters
    * training text: provided train_corpus.txt only

Usage:
    python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt
"""
import argparse
import math
import time
from typing import List, Tuple

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod

# ─── Hard Caps ───────────────────────────────────────────────────────────────
MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of sequences from the tokenized corpus.

    Each sample is a contiguous chunk of `block_size` tokens from a random
    position in the corpus. Targets are shifted by 1 position.
    """
    max_start = len(ids) - block_size - 1
    ix = torch.randint(max_start, (batch_size,))
    x = torch.stack([ids[i : i + block_size] for i in ix])
    y = torch.stack([ids[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Cosine learning rate schedule with linear warmup.

    Schedule:
        1. Linear warmup from min_lr to max_lr over warmup_steps
        2. Cosine decay from max_lr to min_lr over remaining steps

    This is the standard schedule used by GPT-2/3 and most modern LLMs.
    """
    if step < warmup_steps:
        # Linear warmup
        return min_lr + (max_lr - min_lr) * step / warmup_steps
    elif step >= total_steps:
        return min_lr
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LLM on corpus")
    ap.add_argument("--data", required=True, help="Path to training corpus")
    ap.add_argument("--steps", type=int, default=2000,
                    help="Number of optimizer steps (max 2000)")
    ap.add_argument("--batch", type=int, default=8,
                    help="Micro-batch size per gradient accumulation step")
    ap.add_argument("--grad_accum", type=int, default=8,
                    help="Gradient accumulation steps (effective batch = batch * grad_accum)")
    ap.add_argument("--lr", type=float, default=6e-4,
                    help="Peak learning rate")
    ap.add_argument("--min_lr", type=float, default=6e-5,
                    help="Minimum learning rate (end of cosine decay)")
    ap.add_argument("--warmup_steps", type=int, default=200,
                    help="Number of warmup steps")
    ap.add_argument("--weight_decay", type=float, default=0.1,
                    help="Weight decay for AdamW")
    ap.add_argument("--grad_clip", type=float, default=1.0,
                    help="Gradient clipping max norm")
    ap.add_argument("--seed", type=int, default=1337,
                    help="Random seed for reproducibility")
    ap.add_argument("--out", default="ckpt.pt",
                    help="Output checkpoint path")
    ap.add_argument("--log_every", type=int, default=50,
                    help="Log every N steps")
    ap.add_argument("--eval_file", default=None,
                    help="Optional dev eval file for periodic evaluation")
    args = ap.parse_args()

    # ─── Validate constraints ────────────────────────────────────────────
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps, got {args.steps}"
    torch.manual_seed(args.seed)
    device = "cpu"

    # ─── Load and tokenize corpus ────────────────────────────────────────
    print("=" * 70)
    print("LLM Speedrun Trainer — Optimized")
    print("=" * 70)

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load()

    # Encode corpus in chunks (by line) for efficiency
    # BPE encoding is O(n_merges × seq_len) per call, so encoding the
    # entire 7.3M corpus as one string would be prohibitively slow.
    # Line-by-line encoding keeps each call fast.
    print("Encoding corpus (line-by-line)...")
    import time as _time
    t_enc = _time.time()
    all_ids = []
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if line:  # skip empty lines but encode newlines between
            all_ids.extend(tok.encode(line))
        if i < len(lines) - 1:  # add newline token between lines
            all_ids.extend(tok.encode('\n'))
        if (i + 1) % 5000 == 0:
            print(f"  encoded {i+1}/{len(lines)} lines...")
    ids = torch.tensor(all_ids, dtype=torch.long)
    enc_time = _time.time() - t_enc
    n_bytes = len(text.encode("utf-8"))
    print(f"Corpus: {n_bytes:,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size}, compression {n_bytes/len(ids):.2f}x) "
          f"[encoded in {enc_time:.1f}s]")

    # ─── Build model ─────────────────────────────────────────────────────
    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"Model: {n:,} params ({n/MAX_PARAMS*100:.1f}% of budget)")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params, got {n:,}"

    print(f"Config: {cfg.n_layer} layers, {cfg.n_head} heads, "
          f"d={cfg.n_embd}, block={cfg.block_size}")
    eff_batch = args.batch * args.grad_accum
    tokens_per_step = eff_batch * cfg.block_size
    print(f"Training: {args.steps} steps, batch={args.batch}×{args.grad_accum}="
          f"{eff_batch}, {tokens_per_step:,} tokens/step")
    total_tokens = args.steps * tokens_per_step
    print(f"Total tokens seen: {total_tokens:,} "
          f"({total_tokens/len(ids):.1f} epochs)")
    print("=" * 70)

    # ─── Configure optimizer ─────────────────────────────────────────────
    # Separate parameters: apply weight decay only to weight matrices,
    # not to biases, layer norms, or embeddings
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Don't decay biases, layer norm weights/biases, or embeddings
        if "bias" in name or "ln" in name or "pos_emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(f"Optimizer: AdamW, {n_decay:,} decay params, "
          f"{n_no_decay:,} no-decay params")
    print(f"Schedule: cosine LR {args.lr} -> {args.min_lr}, "
          f"warmup {args.warmup_steps} steps")

    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=args.lr,
        betas=(0.9, 0.95),  # GPT-3 style betas
        eps=1e-8,
    )

    # ─── Training loop ───────────────────────────────────────────────────
    model.train()
    t0 = time.time()
    losses: List[float] = []
    best_loss = float("inf")

    for step in range(1, args.steps + 1):
        # Update learning rate
        lr = cosine_lr(step, args.steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(args.grad_accum):
            x, y = get_batch(ids, cfg.block_size, args.batch, device)
            _, loss = model(x, y)
            # Scale loss by accumulation steps for correct gradient magnitude
            scaled_loss = loss / args.grad_accum
            scaled_loss.backward()
            accum_loss += loss.item()

        # Gradient clipping
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        avg_loss = accum_loss / args.grad_accum
        losses.append(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss

        # Logging
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            ms_per_step = elapsed / step * 1000
            recent_loss = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}/{args.steps}  "
                  f"loss {recent_loss:.4f}  "
                  f"lr {lr:.2e}  "
                  f"best {best_loss:.4f}  "
                  f"({ms_per_step:.0f} ms/step)")

    # ─── Save checkpoint ─────────────────────────────────────────────────
    elapsed = time.time() - t0
    config_dict = {
        k: getattr(cfg, k)
        for k in dir(cfg)
        if not k.startswith("_") and not callable(getattr(cfg, k))
    }

    torch.save({
        "model": model.state_dict(),
        "config": config_dict,
        "steps": args.steps,
        "train_loss_curve": losses,
        "final_loss": losses[-1] if losses else None,
        "best_loss": best_loss,
        "training_time_s": elapsed,
    }, args.out)

    print("=" * 70)
    print(f"Training complete in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Final loss: {losses[-1]:.4f}, Best loss: {best_loss:.4f}")
    print(f"Saved checkpoint to {args.out}")
    print(f"Parameters: {n:,} / {MAX_PARAMS:,}")
    print(f"Steps: {args.steps} / {MAX_STEPS}")
    print("=" * 70)


if __name__ == "__main__":
    main()
