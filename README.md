# Smallest Addition Transformer

**6,080 parameters | 100.00% exact-match accuracy** on 10-digit addition (10,000 held-out test problems, fully autoregressive generation).

A 2-layer, 16-dimensional decoder-only transformer that perfectly learns to add any two integers up to 10 digits. Trains in ~10 minutes on a laptop GPU.

## Quick Start

```bash
pip install torch>=2.0.0
```

### Evaluate the pre-trained checkpoint

```bash
python src/eval.py
```

### Run inference on a single example

```bash
python src/eval.py --inference 9999999999 9999999999
# Output: 9999999999 + 9999999999 = 19999999998  [CORRECT]
```

### Train from scratch

```bash
python src/train.py
# ~10 min on Apple MPS, ~5 min on CUDA
# Saves best checkpoint to checkpoints/best.pt
```

## Approach

**Tokenization**: Both operands zero-padded to 10 digits, output reversed and padded to 11 digits. Fixed 35-token sequences with a 15-token vocabulary (digits 0-9, `+`, `=`, PAD, BOS, EOS).

```
Input:  <bos>0000000123+0000000045=
Output: 86100000000<eos>
        ^^^^^^^^^^^ reversed "00000000168" = 168
```

**Why this works**: Zero-padding creates fixed positional correspondence (digit *i* of operand A is always at the same token position). Reversal aligns generation order with carry propagation. Fixed output length eliminates stop-signal learning. Together, these reduce addition to a simple position-invariant digit-by-digit function.

**Architecture**: GPT-style decoder-only transformer. 2 layers, d_model=16, 2 heads, ff_dim=48. Pre-LayerNorm, no bias, weight tying. See [REPORT.md](REPORT.md) for the full experiment log including three architecture sweeps from 400K down to 4K parameters.

## Results

| Metric | Value |
|--------|-------|
| Parameters | 6,080 |
| Test accuracy | 10,000/10,000 (100.00%) |
| Training steps | 30,000 (converges ~22K) |
| Training time | ~10 min (Apple MPS) |

## Training Curves

<p align="center">
<img src="plots/plot_training_loss.png" width="45%">
<img src="plots/plot_accuracy.png" width="45%">
</p>

The model exhibits classic **grokking**: near-zero accuracy for ~4K steps, then a sudden phase transition to 99%+ accuracy.

<p align="center">
<img src="plots/plot_grokking.png" width="45%">
<img src="plots/plot_architecture_sweep.png" width="45%">
</p>

## Repository Structure

```
├── README.md              # This file
├── REPORT.md              # Full research report
├── HANDOFF.md             # Technical handoff for future work
├── report.pdf             # LaTeX PDF report
├── requirements.txt       # Dependencies
├── src/
│   ├── model.py           # Transformer model (6,080 params)
│   ├── data.py            # Data pipeline (preprocess/postprocess)
│   ├── train.py           # Training script
│   └── eval.py            # Evaluation + single-example inference
├── checkpoints/
│   └── best.pt            # Pre-trained checkpoint (100% accuracy)
├── plots/                 # Training curves and sweep results
└── results/
    └── final_results.json # Detailed evaluation output
```

## Full Report

See [REPORT.md](REPORT.md) for the complete experiment log, including:
- Three architecture sweeps (400K → 4K params)
- The grokking/phase transition phenomenon
- Why variable-length formats fail
- The sharp capacity threshold between 4K and 6K parameters
- A [PDF version](report.pdf) with embedded figures
