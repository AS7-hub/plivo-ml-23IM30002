# Baseline Diagnosis

Systematic analysis of every engineering weakness in the starter code, ordered 
by expected impact (highest ROI first).

---

## 1. Byte-Level Tokenizer (CRITICAL)

**Current behavior**: Raw UTF-8 bytes as tokens (vocab=256). Each byte is one token.

**Why it is weak**: Devanagari characters require 3 UTF-8 bytes each. The Hindi 
portion of the corpus (14% of characters) becomes ~33% of all tokens. A 128-token 
context window covers only ~43 Hindi characters. This massively wastes the model's 
capacity on byte-level patterns instead of linguistic patterns.

**Expected impact**: Very high. BPE with vocab=2048 compresses the corpus ~2x, 
giving the model 2x more effective context and making predictions at a higher 
semantic level.

**Difficulty**: Medium (requires implementing BPE training + encode/decode)

**Priority**: ★★★★★

**Improvement**: BPE tokenizer with byte fallback, trained on corpus

---

## 2. Underutilized Parameter Budget (HIGH)

**Current behavior**: Model uses ~1.34M of the 2M allowed parameters.

**Why it is weak**: ~660K parameters of the budget are unused. That's enough for 
3+ additional transformer blocks or a 40% wider network.

**Expected impact**: High. More capacity means better representation of the corpus.

**Difficulty**: Low (just adjust Config)

**Priority**: ★★★★★

**Improvement**: Scale to ~1.9M params with deeper/wider architecture

---

## 3. No Weight Tying (HIGH)

**Current behavior**: `tie_weights = False`. The output projection head has its 
own weight matrix separate from the token embedding.

**Why it is weak**: With vocab=2048 and d=128, weight tying saves 262K parameters 
that could fund ~1.3 additional transformer blocks. Weight tying also acts as a 
regularizer and is standard practice in all modern LLMs.

**Expected impact**: High. Free parameters + regularization.

**Difficulty**: Trivial (one line change)

**Priority**: ★★★★★

**Improvement**: Set `tie_weights = True`

---

## 4. No Learning Rate Schedule (HIGH)

**Current behavior**: Constant LR of 3e-4 throughout training.

**Why it is weak**: 
- No warmup → risk of divergence in early steps when gradients are largest
- No decay → model never settles into a good minimum, keeps "jumping around"
- Constant LR is known to converge slower than cosine/linear decay

**Expected impact**: High. LR schedule is one of the most well-established 
improvements in deep learning optimization.

**Difficulty**: Low (implement cosine schedule function)

**Priority**: ★★★★☆

**Improvement**: Cosine LR with linear warmup (200 steps to peak, cosine to 10% of peak)

---

## 5. Adam Instead of AdamW (MEDIUM)

**Current behavior**: `torch.optim.Adam` with no weight decay.

**Why it is weak**: Without weight decay, the model has no regularization pressure 
to keep weights small. This increases overfitting risk and can lead to training 
instability, especially with a small dataset.

**Expected impact**: Medium. Weight decay is a standard regularizer.

**Difficulty**: Trivial (switch to AdamW, add weight_decay parameter)

**Priority**: ★★★★☆

**Improvement**: AdamW with weight_decay=0.1, separate decay/no-decay param groups

---

## 6. No Gradient Clipping (MEDIUM)

**Current behavior**: No gradient norm clipping.

**Why it is weak**: Without clipping, a single bad batch can produce huge gradients 
that destabilize training. This is especially risky with limited steps — one spike 
can waste dozens of steps recovering.

**Expected impact**: Medium (prevents rare but costly gradient spikes)

**Difficulty**: Trivial (one line of code)

**Priority**: ★★★★☆

**Improvement**: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`

---

## 7. Short Context Window (MEDIUM)

**Current behavior**: `block_size = 128` tokens.

**Why it is weak**: With the byte tokenizer, 128 tokens = 128 bytes ≈ 80 ASCII 
characters. The model can barely see one sentence at a time. With BPE and a 512 
block_size, it can see 512 BPE tokens ≈ 1000+ bytes ≈ several paragraphs.

**Expected impact**: Medium-High (depends on BPE compression ratio)

**Difficulty**: Low (change Config, adjust positional embeddings)

**Priority**: ★★★★☆

**Improvement**: `block_size = 512`

---

## 8. Suboptimal Initialization (MEDIUM)

**Current behavior**: `Normal(0, 0.05)` for all weights.

**Why it is weak**: 
- std=0.05 is larger than typical (GPT-2 uses 0.02)
- No residual scaling → deeper networks accumulate signal variance
- No special treatment for output projections

**Expected impact**: Medium. Proper init helps training converge faster.

**Difficulty**: Low

**Priority**: ★★★☆☆

**Improvement**: GPT-2 init with residual scaling by 1/√(2*n_layer)

---

## 9. Small Batch Size (MEDIUM)

**Current behavior**: `batch_size = 8`, no gradient accumulation.

**Why it is weak**: Small batches produce noisy gradient estimates, especially 
when training on diverse bilingual text. Each batch of 8 × 128 = 1024 tokens 
samples a tiny fraction of the corpus.

**Expected impact**: Medium. Larger effective batch → smoother optimization.

**Difficulty**: Low (gradient accumulation)

**Priority**: ★★★☆☆

**Improvement**: Gradient accumulation (8 micro-batches of 8 = effective 64)

---

## 10. No Dropout (LOW-MEDIUM)

**Current behavior**: `dropout = 0.0`

**Why it is weak**: With ~1.9M parameters and only 2000 steps over a 7.3MB corpus, 
some regularization helps prevent overfitting to frequently-seen patterns.

**Expected impact**: Low-Medium. Effect depends on model capacity vs data volume.

**Difficulty**: Trivial (change Config)

**Priority**: ★★★☆☆

**Improvement**: `dropout = 0.1`

---

## 11. No Embedding Scaling (LOW)

**Current behavior**: Token embeddings used as-is.

**Why it is weak**: In deeper networks, unscaled embeddings can be dwarfed by 
residual stream additions. Scaling by √d keeps the magnitude balanced.

**Expected impact**: Low (mostly matters for stability in deeper networks)

**Difficulty**: Trivial

**Priority**: ★★☆☆☆

**Improvement**: Scale token embeddings by √n_embd

---

## 12. AdamW Beta Values (LOW)

**Current behavior**: Default betas (0.9, 0.999).

**Why it is weak**: GPT-3 and subsequent models use (0.9, 0.95) for faster 
adaptation with noisy gradients and limited training steps.

**Expected impact**: Low. Marginal but free improvement.

**Difficulty**: Trivial

**Priority**: ★★☆☆☆

**Improvement**: betas=(0.9, 0.95)

---

## Summary: ROI-Ordered Improvement List

| Rank | Change | Impact | Effort | Priority |
|------|--------|--------|--------|----------|
| 1 | BPE tokenizer | Very High | Medium | ★★★★★ |
| 2 | Use full param budget | High | Low | ★★★★★ |
| 3 | Weight tying | High | Trivial | ★★★★★ |
| 4 | LR schedule (cosine + warmup) | High | Low | ★★★★☆ |
| 5 | AdamW with weight decay | Medium | Trivial | ★★★★☆ |
| 6 | Gradient clipping | Medium | Trivial | ★★★★☆ |
| 7 | Longer context (512) | Medium-High | Low | ★★★★☆ |
| 8 | GPT-2 initialization | Medium | Low | ★★★☆☆ |
| 9 | Gradient accumulation | Medium | Low | ★★★☆☆ |
| 10 | Dropout | Low-Medium | Trivial | ★★★☆☆ |
| 11 | Embedding scaling | Low | Trivial | ★★☆☆☆ |
| 12 | AdamW betas | Low | Trivial | ★★☆☆☆ |
