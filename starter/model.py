"""Optimized GPT model for the LLM speedrun project.

Architecture decisions:
    - Pre-norm Transformer (LayerNorm before attention/MLP, not after)
    - Weight tying between token embedding and output head
    - GPT-2 style initialization with residual scaling
    - Embedding scaling by sqrt(n_embd) for stability
    - Configurable depth/width to maximize the 2M parameter budget
    - RoPE-compatible but using learned positional embeddings for simplicity

Key changes from baseline:
    1. Weight tying (saves vocab_size * n_embd params)
    2. GPT-2 initialization: Normal(0, 0.02) + residual scaling by 1/sqrt(2*n_layer)
    3. Deeper network (8 layers vs 4) with narrower width (128 vs 160)
    4. 4x longer context (512 vs 128)
    5. Dropout for regularization
    6. Embedding scaling for training stability
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    """Model configuration — all public attributes are auto-saved to checkpoint."""

    # --- Tokenizer ---
    vocab_size: int = 2048       # BPE vocab (256 byte + 1792 merges)

    # --- Architecture ---
    block_size: int = 512        # context window (4x baseline)
    n_layer: int = 8             # transformer depth (2x baseline)
    n_head: int = 8              # attention heads
    n_embd: int = 128            # embedding dimension
    dropout: float = 0.1         # regularization
    tie_weights: bool = True     # share tok_emb and head weights
    bias: bool = True            # use bias in linear layers

    # --- Initialization ---
    init_std: float = 0.02       # GPT-2 init std (baseline was 0.05)


class SelfAttention(nn.Module):
    """Multi-head self-attention with causal masking.

    Uses PyTorch's scaled_dot_product_attention for efficiency.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, (
            f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})"
        )
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # Combined QKV projection for efficiency
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)

        # Reshape: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Efficient attention with causal mask
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )

        # Merge heads: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Feed-forward network with GELU activation.

    Standard 4x expansion ratio as in GPT-2.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    """Transformer block with pre-norm architecture.

    Pre-norm (LN → Attn/MLP → residual add) is more stable than post-norm
    for training, especially important with limited steps.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """GPT language model optimized for the 2M parameter budget.

    Key optimizations over baseline:
        - Weight tying saves vocab_size * n_embd parameters
        - GPT-2 initialization with residual scaling
        - Embedding scaling by sqrt(n_embd) for stable training
        - Deeper (8 layers) with moderate width (128)
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        # Token and position embeddings
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])

        # Final layer norm and output projection
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: share token embedding weights with output head
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        # Embedding scaling factor
        self._embd_scale = math.sqrt(cfg.n_embd)

        # Initialize weights
        self.apply(self._init_weights)
        # Apply residual scaling (GPT-2 style)
        self._init_residual_scaling(cfg)

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 style initialization.

        - Linear/Embedding: Normal(0, 0.02)
        - Biases: zero
        - LayerNorm: weight=1, bias=0 (PyTorch default, kept for clarity)
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _init_residual_scaling(self, cfg: Config) -> None:
        """Scale residual projection weights by 1/sqrt(2*n_layer).

        This prevents the residual stream from growing too large in deep
        networks. Each block contributes two residual additions (attn + mlp),
        so we scale by 1/sqrt(2 * n_layer) following GPT-2.
        """
        scale = 1.0 / math.sqrt(2.0 * cfg.n_layer)
        for block in self.blocks:
            # Scale the output projections of attention and MLP
            nn.init.normal_(block.attn.proj.weight, mean=0.0,
                            std=cfg.init_std * scale)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0,
                            std=cfg.init_std * scale)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            idx: Token indices, shape (B, T)
            targets: Target token indices, shape (B, T). If provided, computes loss.

        Returns:
            Tuple of (logits, loss). Loss is None if targets not provided.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, (
            f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
        )

        # Token + positional embeddings with scaling
        pos = torch.arange(T, device=idx.device)
        tok = self.tok_emb(idx) * self._embd_scale  # scale embeddings
        x = self.drop(tok + self.pos_emb(pos)[None, :, :])

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Output projection
        logits = self.head(self.ln_f(x))

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def n_params(self) -> int:
        """Count total parameters (respecting weight tying)."""
        return sum(p.numel() for p in self.parameters())
