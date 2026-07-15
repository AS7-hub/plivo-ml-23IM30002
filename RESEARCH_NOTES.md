# Research Notes

Pre-implementation analysis of potential optimizations for the LLM speedrun 
within the hard constraints (2000 steps, 2M params, CPU only, PyTorch only).

---

## 1. Weight Tying

**Description**: Share the token embedding matrix with the output projection head.

**Pros**:
- Saves `vocab_size × n_embd` parameters (with BPE 2048: saves 262K params)
- Acts as implicit regularizer (input/output representations must be compatible)
- Standard in GPT-2/3, BERT, T5 — well-established technique
- Reduces memory footprint

**Cons**:
- Theoretically limits expressiveness (can't learn different input/output representations)
- With very large vocabularies, may slightly hurt perplexity

**Complexity**: Trivial (one line: `self.head.weight = self.tok_emb.weight`)

**Expected gain**: Medium-High (the saved params fund 1.3 extra transformer blocks)

**Parameter cost**: Saves 262K params

**Training cost**: None (same forward/backward cost)

**Risk**: Very low

**Verdict**: ✅ IMPLEMENT

---

## 2. Residual Initialization (GPT-2 Style)

**Description**: Scale the output projections of attention and MLP by `1/√(2*n_layer)` at initialization.

**Pros**:
- Prevents residual stream variance from growing linearly with depth
- Critical for 8+ layer networks
- Well-established (GPT-2 paper, GPT-3, PaLM)

**Cons**:
- Minimal — standard practice

**Complexity**: Low (modify init function)

**Expected gain**: Medium (faster convergence, especially important with only 2000 steps)

**Parameter cost**: None

**Training cost**: None

**Risk**: Very low

**Verdict**: ✅ IMPLEMENT

---

## 3. Cosine LR Schedule with Warmup

**Description**: Linear warmup from min_lr to peak_lr, then cosine decay back to min_lr.

**Pros**:
- Warmup prevents early training instability (gradients are largest at random init)
- Cosine decay helps model converge to sharper minima
- Standard in all modern LLM training (GPT, LLaMA, etc.)
- With only 2000 steps, every step counts — need efficient optimization

**Cons**:
- Warmup "wastes" ~10% of steps with suboptimal LR (but this is necessary)
- Requires choosing peak LR and min LR

**Complexity**: Low (simple function)

**Expected gain**: High (well-documented improvement over constant LR)

**Parameter cost**: None

**Training cost**: None

**Risk**: Low (standard practice, well-understood)

**Verdict**: ✅ IMPLEMENT (200 step warmup, peak 6e-4, min 6e-5)

---

## 4. AdamW with Weight Decay

**Description**: Use AdamW optimizer with decoupled weight decay.

**Pros**:
- Weight decay regularizes the model (prevents weight magnitude explosion)
- Decoupled implementation is theoretically correct (vs L2 in Adam)
- Standard in modern LLM training

**Cons**:
- Need to separate decay/no-decay parameter groups (biases, LN should not decay)

**Complexity**: Low (separate param groups, switch optimizer)

**Expected gain**: Medium

**Parameter cost**: None

**Training cost**: Negligible

**Risk**: Low

**Verdict**: ✅ IMPLEMENT (weight_decay=0.1)

---

## 5. Gradient Clipping

**Description**: Clip gradient global norm to max 1.0.

**Pros**:
- Prevents catastrophic gradient spikes
- With only 2000 steps, one spike = significant wasted training
- Standard practice

**Cons**:
- None significant

**Complexity**: Trivial

**Expected gain**: Low-Medium (insurance, not optimization)

**Parameter cost**: None

**Training cost**: Negligible (one norm computation)

**Risk**: Very low

**Verdict**: ✅ IMPLEMENT

---

## 6. BPE Tokenizer

**Description**: Replace byte-level tokenizer with BPE trained on corpus.

**Pros**:
- Hindi characters (3 bytes) → 1-2 BPE tokens (1.5-3x compression)
- English bigrams/common words → fewer tokens
- Corpus compressed from ~7.3M to ~3-4M tokens
- Same context window covers 2x+ more text
- Predictions are at a higher semantic level

**Cons**:
- Larger vocabulary requires more embedding parameters
- BPE encoding is slower than byte encoding
- Must maintain lossless roundtrip guarantee

**Complexity**: Medium (implement BPE training + encode/decode from scratch)

**Expected gain**: Very high — this is the single highest-impact change

**Parameter cost**: +262K params for embeddings (with vocab=2048, d=128)
  But weight tying makes this shared with output head.

**Training cost**: BPE training takes ~5-15 min; encoding is O(n²) in worst case 
  but practically fast with priority-based merge application.

**Risk**: Medium (must verify lossless roundtrip exhaustively)

**Verdict**: ✅ IMPLEMENT (vocab=2048)

---

## 7. Longer Context (block_size=512)

**Description**: Increase context window from 128 to 512 tokens.

**Pros**:
- With BPE, 512 tokens ≈ 1000+ bytes of text (several paragraphs)
- Better long-range dependency modeling
- Wikipedia text has long paragraphs with cross-references

**Cons**:
- Attention is O(T²) — 512 is 16x more computation than 128
- More position embedding parameters (512×128 = 65K vs 128×128 = 16K)
- Slower training on CPU

**Complexity**: Trivial (change Config)

**Expected gain**: Medium-High

**Parameter cost**: +49K for position embeddings

**Training cost**: Moderate increase (attention cost)

**Risk**: Low

**Verdict**: ✅ IMPLEMENT

---

## 8. Gradient Accumulation

**Description**: Accumulate gradients over 8 micro-batches before updating.

**Pros**:
- Effective batch size of 64 × 512 = 32K tokens per step
- Smoother gradient estimates → better convergence
- CPU-friendly (small micro-batches fit in cache)
- With 2000 steps × 32K tokens = 64M tokens seen (with repetition)

**Cons**:
- Each optimizer step takes 8x longer wall time
- Total training time ~20-40 min on CPU

**Complexity**: Low

**Expected gain**: Medium

**Parameter cost**: None

**Training cost**: 8x more compute per optimizer step

**Risk**: Low (may need to reduce if too slow)

**Verdict**: ✅ IMPLEMENT (start with accum=8, reduce if too slow)

---

## 9. Embedding Scaling by √d

**Description**: Scale token embeddings by √n_embd before adding positional embeddings.

**Pros**:
- Keeps embedding magnitudes proportional to positional embeddings
- Improves training stability in deeper networks
- Used in original Transformer paper (Vaswani et al.)

**Cons**:
- May interact with initialization; needs testing

**Complexity**: Trivial

**Expected gain**: Low

**Parameter cost**: None

**Training cost**: None

**Risk**: Very low

**Verdict**: ✅ IMPLEMENT

---

## 10. Dropout

**Description**: Apply dropout to embeddings, attention, and MLP outputs.

**Pros**:
- Regularizes model, prevents overfitting
- With 1.9M params and ~3-4M BPE tokens, model is slightly overparameterized

**Cons**:
- With only 2000 steps, the model may underfit rather than overfit
- Dropout slows convergence

**Complexity**: Trivial

**Expected gain**: Uncertain (depends on overfitting vs underfitting regime)

**Parameter cost**: None

**Training cost**: Negligible

**Risk**: Low (can always set to 0 if it hurts)

**Verdict**: ✅ IMPLEMENT (0.1, conservative)

---

## Ideas Considered But Not Implemented

### RoPE (Rotary Positional Embeddings)
- **Why not**: Adds complexity, learned positions work fine for fixed-length context.
  RoPE shines for variable-length extrapolation, which we don't need.

### ALiBi (Attention with Linear Biases)
- **Why not**: Similar to RoPE — complexity vs marginal gain for fixed 512 context.

### SwiGLU / GeGLU Activation
- **Why not**: Requires 3 projections instead of 2 in MLP, costing ~33% more 
  parameters per block. With our tight budget, standard GELU with 4x expansion 
  is more parameter-efficient.

### Mixture of Experts
- **Why not**: Complexity explosion, minimal benefit at 1.9M scale.

### State Space Models (Mamba)
- **Why not**: Required `mamba-ssm` package is explicitly forbidden. 
  Could implement from scratch but the complexity:benefit ratio is poor.

### Larger Vocab (4096+)
- **Why not**: With weight tying and d=128, going to vocab=4096 costs 524K in 
  embeddings. This leaves room for only ~5-6 layers at d=128. The depth loss 
  likely outweighs the compression gain.

### Knowledge Distillation
- **Why not**: No pretrained weights allowed.
