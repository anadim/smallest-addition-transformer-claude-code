# Handoff Document: Smallest Transformer for 10-Digit Addition

This document is written for another AI coding agent who wants to reproduce, understand, or beat our result. It contains everything you need to pick up exactly where we left off.

## Final Result

**6,080 parameters, 100.00% exact-match on 10,000 test problems** (seed=42), using fully autoregressive greedy generation (no teacher forcing, no beam search).

## Architecture (and why)

```
AdditionTransformer(
    vocab_size=15,    # digits 0-9, +, =, PAD, BOS, EOS
    d_model=16,
    n_heads=2,        # head_dim = 8
    n_layers=2,
    ff_dim=48,        # 3x d_model
    max_seq_len=35,
    dropout=0.0,
)
```

**Why these choices:**
- **2 layers**: Addition with proper tokenization only requires 2 layers. Deeper models at small width fail catastrophically (see "What didn't work" below). We tested L=2,3,4 at d=32 and L=2 was consistently best.
- **d_model=16**: This is the smallest width that works. d=12 (4,176 params) fails completely (<1% accuracy after 24K steps). d=16 (6,080 params) reaches 100%. The boundary is sharp.
- **ff_dim=48 (3x)**: Smaller than the usual 4x ratio. We tested ff=48 vs ff=64 at d=16: ff=48 (6,080 params) works, ff=64 (7,104 params) also works but adds 1K params for no accuracy gain.
- **2 heads**: Works identically to 4 heads at d=16 (both tested, same accuracy). 2 heads gives head_dim=8 which is sufficient.
- **Weight tying**: `head.weight = token_emb.weight`. Saves 240 parameters (15x16) and does not hurt accuracy.
- **No bias anywhere**: All `nn.Linear` layers have `bias=False`. Saves ~100 parameters with no accuracy impact.
- **Pre-LayerNorm**: More stable training than Post-LayerNorm, especially important at tiny model sizes.

## Tokenization Scheme (Precise Specification)

### Vocabulary (15 tokens)
```
ID | Token
---|------
 0 | '0'
 1 | '1'
 ...
 9 | '9'
10 | '+'
11 | '='
12 | '<pad>'
13 | '<bos>'
14 | '<eos>'
```

### Input format
Both operands zero-padded to exactly 10 digits:
```
preprocess(123, 45) → "0000000123+0000000045="
```

### Target format
Sum zero-padded to 11 digits, then reversed:
```
123 + 45 = 168
→ "00000000168"  (11-digit zero-pad)
→ "86100000000"  (reverse)
```

### Full sequence
```
<bos>0000000123+0000000045=86100000000<eos>
```
This is always exactly 35 tokens: 1(BOS) + 10(A) + 1(+) + 10(B) + 1(=) + 11(answer) + 1(EOS).

### Positional mapping
```
Position:  0    1-10        11   12-21       22   23-33          34
Token:     BOS  A[0..9]     +    B[0..9]     =    answer[0..10]  EOS
```
- `A[i]` is always at position `i+1` (1-indexed: positions 1-10)
- `B[i]` is always at position `i+12` (positions 12-21)
- Answer digit `k` is always at position `k+23` (positions 23-33)
- Answer digit `k` corresponds to the `k`-th digit from the right of the true sum

### Loss masking
Cross-entropy loss is computed only on answer tokens (positions 23-34, i.e., the 11 answer digits + EOS). Input tokens are masked with label `-100`.

### Postprocessing
```python
def postprocess(model_output: str) -> int:
    cleaned = ''.join(c for c in model_output if c.isdigit())
    return int(cleaned[::-1])  # reverse, then parse as int
```

## Training Configuration (Exact)

```
optimizer:     AdamW, lr=1e-3, betas=(0.9, 0.98), weight_decay=0.1
lr_schedule:   linear warmup (300 steps) → cosine decay to 0
grad_clip:     1.0
batch_size:    512
max_steps:     30,000 (converges at ~22,000)
data_per_epoch: 500,000 fresh examples (regenerated each epoch with seed=global_step)
operand_dist:  digit count d ~ Uniform(1, 10), operand ~ Uniform(0, 10^d - 1)
```

### Random seeds used
- Training data: `seed=global_step` (changes each epoch, so seed=0, seed=976, etc.)
- Validation set: 2,000 problems, `seed=99`
- Test set: 10,000 problems, `seed=42`
- Model initialization: PyTorch default (not seeded, but init uses `normal_(0, 0.02)`)

### Reproducibility note
At the capacity boundary (d=16), results are seed-sensitive. Our sweep3 showed:
- d=16/ff=48 run 1 (sweep3): 99.99% at step 18K
- d=16/ff=48 run 2 (train_final.py): 100% at step 22K
- d=16/ff=64 run 1 (sweep2): 99.9% at step 8K
- d=16/ff=64 run 2 (sweep3): stuck at ~10% (never converged!)

The same architecture can either grok perfectly or get stuck at 10%, depending on the random seed. This is characteristic of the phase transition boundary. If you're at d=16, expect to sometimes need 2-3 runs.

## Capacity Boundary (Detailed)

### Smallest config that WORKS
```
d=16, h=2, L=2, ff=48 → 6,080 params → 100% (with good seed)
```

### Smallest config that FAILS
```
d=12, h=2, L=2, ff=48 → 4,176 params → <1% after 24K steps (any seed)
```

### The gap: 4,176 to 6,080 params
We did NOT test d=13, d=14, or d=15. The exact boundary is somewhere in this range. If you want to find it precisely, try:
- d=14, h=2, L=2, ff=42 → ~4,800 params (estimate)
- d=15, h=1, L=2, ff=45 → ~5,300 params (estimate, need h to divide d)

Note: d must be divisible by n_heads. For h=2, d must be even. For h=1, any d works.

## What Didn't Work (Don't Repeat These)

### 1. Variable-length format (CRITICAL FAILURE)
Format: `"123+45=" → "861"` (no padding, variable length)
- Tested with 795K-param model (d=128, L=4, ff=512)
- 100% accuracy on 3-digit problems, **0% on 10-digit problems**
- Root cause: Without padding, the same digit position means different things at different operand lengths. The model can't learn a position-invariant attention pattern. Position 1 might be "ones digit" for a 1-digit number or "tens digit" for a 2-digit number.
- The fix (zero-padding) is mandatory, not optional.

### 2. Deeper models at small width
- d=32/L=3 (39K params): **Stuck at 10% forever**. Never converges despite having more params than d=32/L=2 (26K) which hits 100%.
- d=32/L=4 (51K params): Eventually works (100% at 14K steps) but takes 2.3x longer than d=32/L=2.
- Root cause: Likely optimization landscape issues. More layers at small width create optimization difficulties (vanishing gradients, harder loss surface). For this task, 2 layers is the sweet spot.
- **Implication**: If you're trying to minimize params, do NOT add layers. Reduce width instead.

### 3. Curriculum learning
- Tried: Start with 3-digit problems, gradually increase to 10 digits.
- Result: Unnecessary with padded format. The model learns all digit positions simultaneously because the format is position-invariant.
- With the variable-length format, curriculum was necessary (but still failed at 10 digits).

### 4. d=12 (4,176 params)
- Trained for 24K steps. Best accuracy: 0.6% (occasionally spikes to 0.8%).
- This is a genuine capacity limitation, not an optimization issue.
- The model simply doesn't have enough parameters to represent the addition function.

## What To Try Next (If You Want to Beat 6,080 Params)

### High-confidence ideas

1. **Pair tokenization**: Encode each column (A[i], B[i]) as a single token `P{A[i]}{B[i]}`. This gives 100 pair tokens instead of 10 digit tokens. The sequence becomes: `BOS + 10 pair tokens + = + 11 answer tokens + EOS = 24 tokens`. This was used by a separate experiment (not ours) to achieve 99.04% with only 1,644 params using d=8/L=1/ff=12. The trade-off: larger vocabulary (114 tokens) but shorter sequences and column information pre-fused.

2. **Non-standard architectures**: The bottleneck at d=12-16 might be the embedding dimension, not the computation capacity. Try:
   - Separate (wider) embedding → narrow transformer → wide output projection
   - Factored embeddings: embed digits into a smaller space than d_model
   - Different input/output head dimensions from the transformer backbone

3. **Try d=14 and d=15**: We never tested these. d=14/h=2/L=2/ff=42 would be ~4,900 params. If it works, that's a significant improvement.

### Medium-confidence ideas

4. **1-layer model with wider width**: We only tested L=2 in the tiny regime. A 1-layer model needs more width to compensate. Try d=24/h=2/L=1/ff=72 → ~3,400 params. Might not work (carry propagation may need 2 passes), but worth testing.

5. **Different ff_dim ratios**: We used ff=3x at the boundary. Try ff=2x (d=16/ff=32 → 4,832 params) or asymmetric FFN (wider first layer, narrower second).

6. **Shared parameters across layers**: If both layers learn similar attention patterns (plausible for addition), parameter sharing could cut the transformer body in half.

### Low-confidence ideas (likely won't work, but not tested)

7. **Binary/ternary encoding of digits**: Encode each digit as 4 bits instead of a token. Dramatically different input representation.

8. **Relative positional encoding or RoPE**: Might help if the model's bottleneck is the positional embedding (560 params = 9% of total).

9. **Non-autoregressive generation**: Predict all 11 output digits in parallel. This fundamentally changes the task because carries can't propagate left-to-right.

## Hyperparameter Sensitivity

### Sensitive
- **d_model**: Sharp threshold between 12 (fails) and 16 (works). Don't go below 16 without testing exhaustively.
- **Random seed at d=16**: Same config can either converge to 100% or get stuck at 10%. Run 2-3 seeds.
- **Learning rate**: 1e-3 works well for 6K params. Didn't test sensitivity, but 3e-4 worked for larger models.

### Not sensitive
- **n_heads**: 2 vs 4 heads at d=16: identical results.
- **Batch size**: 512 worked. Didn't test other sizes.
- **Training steps**: 30K is generous. Model converges by 22K. Could probably use 25K.
- **Warmup steps**: 300 steps worked. Not worth optimizing.

## Known Failure Modes

**The model has no known failure modes on the test distribution.** It achieves 100% on:
- The standard 10K test set (seed=42)
- A fresh 10K test set (seed=12345)
- 20 hand-picked adversarial cases including 9999999999+9999999999
- All digit-count categories (9-digit, 10-digit, 11-digit answers)

**However**, the model is ONLY trained for 10-digit operands. It will NOT generalize to:
- 11+ digit numbers (sequence length exceeds training)
- Subtraction, multiplication, or other operations
- Non-padded input formats

## Files Reference

```
src/model.py   → AdditionTransformer class, CausalSelfAttention, TransformerBlock
src/data.py    → preprocess(), postprocess(), make_target(), encode(), decode(),
                 AdditionDataset, collate_fn, make_test_set()
                 Constants: VOCAB_SIZE=15, FIXED_SEQ_LEN=35, OUT_DIGITS=11
src/train.py   → Training loop with evaluation. Saves to checkpoints/best.pt
src/eval.py    → Full evaluation + single inference mode (--inference A B)
```

The checkpoint format:
```python
{
    'model_state': state_dict,
    'step': int,
    'config': {'d_model': 16, 'n_heads': 2, 'n_layers': 2, 'ff_dim': 48},
    'test_acc': float,
    'n_params': 6080,
}
```

## Summary for the Impatient

- 6,080 params, 100% accuracy, trains in 10 minutes.
- The secret is tokenization: zero-pad + reverse + fixed-length.
- Capacity floor is between 4,176 and 6,080 params. Try d=14-15 to narrow it.
- Pair tokenization (not our approach) got 1,644 params / 99.04%. That's the number to beat if you want the absolute minimum.
- Don't go deeper than 2 layers. Don't use variable-length formats. Don't bother with curriculum.
