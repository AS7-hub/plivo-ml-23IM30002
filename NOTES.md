# Notes: Best Configuration

1. **BPE tokenizer (vocab=2048)** trained on the corpus compresses Hindi 
   text from 3 bytes/char to ~1-2 tokens/char, doubling effective context.

2. **Weight tying** between token embeddings and output head saves 262K 
   parameters, funding 2 extra transformer layers within the budget.

3. **8-layer, 128-dim architecture** (1.91M params) uses 95% of the budget; 
   deeper networks learn hierarchical features better than wider/shallower.

4. **512-token context** (4× baseline) lets the model see full paragraphs, 
   crucial for Wikipedia-style text with long-range coherence.

5. **Cosine LR (6e-4 → 6e-5) with 200-step warmup** follows GPT-2/3 
   practice; warmup prevents early instability, decay finds sharper minima.

6. **AdamW with weight_decay=0.1** and separate parameter groups provides 
   regularization without decaying biases or layer norms.

7. **Gradient accumulation (8×)** gives effective batch size 64 for 
   smoother optimization without requiring GPU-scale memory.

8. **GPT-2 initialization (std=0.02)** with residual scaling 
   (1/√(2×n_layer)) prevents deep network signal explosion.

9. **Gradient clipping (max_norm=1.0)** prevents rare but costly gradient 
   spikes that waste precious training steps.

10. The combination works because each change addresses a different failure 
    mode: tokenizer fixes data representation, architecture fixes capacity, 
    and training optimization fixes convergence efficiency.
