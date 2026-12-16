# mini-gpt
A from-scratch causal self-attention module in PyTorch.

## Setup
```bash
uv sync
```
This installs all dependencies including the dev group (pytest, pytest-asyncio).

## Run
```
uv run attention
input   (2, 5, 8)
output  (2, 5, 4)
weights (2, 5, 5)

weights[0] (batch 0):
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5260, 0.4740, 0.0000, 0.0000, 0.0000],
        [0.3110, 0.4050, 0.2840, 0.0000, 0.0000],
        [0.1560, 0.2210, 0.4270, 0.1960, 0.0000],
        [0.2120, 0.3010, 0.1120, 0.1700, 0.2050]], grad_fn=<RoundBackward1>)

row sums (should all be 1.0):
tensor([[1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
        [1.0000, 1.0000, 1.0000, 1.0000, 1.0000]], grad_fn=<SumBackward1>)

above-diagonal entries (should all be 0):
tensor([0.], grad_fn=<Unique2Backward0>)

causality: max |Δ| in positions 0–3 after perturbing pos 4:
  0.00e+00  (should be ~0)
```
Prints a forward pass on a random (2, 5, 8) tensor and verifies:
- output shape is (B, T, d_k)
- each attention row sums to 1
- all above-diagonal weights are exactly 0
- causality: perturbing a future token leaves earlier outputs unchanged

## Tests
```bash
uv run pytest -v
```

## Worked Example

Projections are skipped; Q, K, V are taken as given. T = 3, d_k = 2, so the scale is 1/sqrt(2) ≈ 0.707.
```
Q = [[1, 0],        K = [[1, 0],        V = [[10,  0],
      [0, 1],            [1, 1],              [ 0, 10],
      [1, 1]]            [0, 1]]              [10, 10]]
```
### Step 1 — Scaled scores (Q·transpose(K) / sqrt(2))
```
[[0.707, 0.707, 0.000],
 [0.000, 0.707, 0.707],
 [0.707, 1.414, 0.707]]
```
Each entry measures how well a query aligns with a key. Row 0's first two scores are equal because Q[0]=[1,0] has the same dot product with K[0]=[1,0] and K[1]=[1,1].

### Step 2 — Causal mask → softmax
Set every entry above the diagonal to −∞, then softmax each row. Masked entries collapse to 0, so rows still sum to 1:
```
weights = [[1.000, 0.000, 0.000],
           [0.330, 0.670, 0.000],
           [0.248, 0.503, 0.248]]
```
- Row 0 can only see itself. Its sole non-masked score is 0.707 → softmax gives 1.0. Output is exactly V[0] = [10, 0].
- Row 2's middle score (1.414) is the largest. Token 1's key [1,1] is most aligned with Q[2]=[1,1], so it grabs just over half the weight (0.503). Attention is a weighted average of values; the weights encode relevance.

### Step 3 — Weighted sum (weights @ V)
```
[[10.00,  0.00],
 [ 3.30,  6.70],
 [ 4.97,  7.52]]
```
Row 1 is a blend: 0.330·[10,0] + 0.670·[0,10] = [3.30, 6.70]. Row 2 mixes all three values, weighted toward the middle one.

### Pitfalls
| Mistake | Why it breaks |
|---|---|
| Mask *after* softmax | Rows with masked entries no longer sum to 1 |
| `softmax(dim=-2)` | Softmaxes across queries instead of keys |
| `K.transpose(-1, -2)` typo | Silently wrong when batch dim is present |
| Hardcoding `d_k = n_embd` | Breaks when projection size differs from embedding size |
| Building mask with `torch.triu` instead of `torch.tril` | Inverts causality — attends to the future |