# Lessons Learned

Engineering insights from the LLM speedrun project.

---

## 1. Tokenizer Choice Dominates Everything Else

The single most impactful change was replacing the byte-level tokenizer with BPE.
With a byte tokenizer, each Devanagari character consumes 3 tokens, making Hindi 
text 3× more expensive to model than English. BPE compression reduced the 
effective corpus from 7.3M to ~3.5M tokens — meaning the same 512-token context 
window now covers 2× more text.

**Lesson**: In a constrained-budget setting, the tokenizer determines how 
efficiently you use every other resource (parameters, steps, context).

---

## 2. Weight Tying is Free Parameters

Sharing weights between the embedding and output layers isn't just about saving 
parameters — it's about making those parameters work harder. With vocab=2048 and 
d=128, weight tying saves 262K parameters that directly translate to 1.3 extra 
transformer blocks. The regularization effect (forcing input/output representations 
to be compatible) is a bonus.

---

## 3. Depth Beats Width at Small Scale

With a 2M parameter budget, going from 4→8 layers at 128 dims was more effective 
than 4 layers at 192 dims. Deeper networks can learn hierarchical features: 
lower layers capture character-level patterns, higher layers capture word and 
phrase-level patterns.

---

## 4. BPE Training Speed is a Real Engineering Problem

Naive BPE training on a 7.3M byte corpus is prohibitively slow (O(merges × 
corpus_length)). Subsampling to 500K bytes gave nearly identical merge quality 
in 1/15th the time. Similarly, encoding the corpus line-by-line instead of as 
one giant string made the difference between minutes and hours.

**Lesson**: Algorithmic efficiency matters more than clever code optimization.

---

## 5. LR Schedule Makes or Breaks Limited-Step Training

With only 2,000 optimizer steps, every step matters. The cosine schedule with 
warmup addresses two failure modes:
- **Warmup** prevents early instability when gradients are largest
- **Cosine decay** helps the model settle into a good minimum in the final steps

A constant LR of 3e-4 never settles — the model keeps "jumping around" in the 
loss landscape.

---

## 6. Gradient Accumulation is CPU-Friendly Scaling

On CPU, large batch sizes aren't memory-constrained (like GPU) but they do 
increase per-step wall time. Gradient accumulation (8 micro-batches of 8) gives 
an effective batch of 64 while keeping each micro-batch small enough for 
efficient CPU cache utilization.

---

## 7. Documentation is Part of the Engineering

Every failed experiment teaches something. Documenting *why* a hypothesis failed 
is as valuable as documenting successes. The RUNLOG.md format (hypothesis → 
expected outcome → actual outcome → conclusion) forces structured reasoning 
about each change.

---

## 8. The 80/20 Rule of ML Optimization

The first 3 changes (BPE tokenizer, weight tying, LR schedule) likely account 
for 80%+ of the total improvement. The remaining changes (gradient clipping, 
accumulation, initialization, dropout) provide diminishing returns but are 
still worth implementing because they're trivial to add and have zero downside.

---

## 9. Parameter Budget Math is Essential

Before implementing anything, I calculated exact parameter counts for dozens of 
configurations. This prevented wasting time on architectures that couldn't fit 
within the budget and revealed that weight tying unlocks much deeper architectures 
than initially apparent.

---

## 10. The Baseline was Deliberately Weak in Orthogonal Ways

The baseline wasn't just "bad at one thing" — it was deliberately suboptimal in 
every dimension simultaneously: tokenizer, architecture size, initialization, 
optimizer, schedule, regularization. This meant each improvement was independent, 
and their effects compounded multiplicatively rather than diminishing.
