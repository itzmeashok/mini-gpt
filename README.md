# mini-gpt
A from-scratch causal self-attention module in PyTorch.

## Setup
```bash
uv sync
```
This installs all dependencies including the dev group (pytest, pytest-asyncio).

## Run
```
uv run attention # the default choise is single_head
uv run attention --type single_head
uv run attention --type multi_head
uv run block
```
Both print a forward pass on a random (2, 5, 8) tensor and verify:
- output shape is correct ((B, T, d_k) single / (B, T, C) multi)
- each attention row sums to 1
- all above-diagonal weights are exactly 0
- causality: perturbing a future token leaves earlier outputs unchanged

### Single head output
```
uv run attention --type single_head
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

### Multi head output
```
uv run attention --type multi_head
input   (2, 5, 8)
output  (2, 5, 8)
weights (2, 4, 5, 5)

weights[0, 0] (batch 0, head 0):
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.6160, 0.3840, 0.0000, 0.0000, 0.0000],
        [0.2920, 0.3650, 0.3440, 0.0000, 0.0000],
        [0.2200, 0.2610, 0.2430, 0.2760, 0.0000],
        [0.1850, 0.1820, 0.2080, 0.2170, 0.2090]], grad_fn=<RoundBackward1>)

row sums (should all be 1.0):
tensor([[[1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000]],

        [[1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000]]], grad_fn=<SumBackward1>)

above-diagonal entries (should all be 0):
tensor([0.], grad_fn=<Unique2Backward0>)

causality: max |Δ| in positions 0–3 after perturbing pos 4:
  0.00e+00  (should be ~0)
```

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

### How Multi-Head Works
The embedding dimension C is split into h heads, each of width d_k = C/h:
```
x (B, T, C)
  → Q, K, V projections: (B, T, C) each
  → reshape: (B, T, C) → (B, h, T, d_k)
  → scaled dot-product per head: (B, h, T, T)
  → causal mask + softmax
  → weighted sum: (B, h, T, d_k)
  → concat heads: (B, h, T, d_k) → (B, T, C)
  → output projection: (B, T, C)
```
All h heads run in parallel via batched matmuls — no Python loop. The output projection mixes information across heads.

### Decoder Block

Pre-norm: `x + attn(ln1(x))` then `x + mlp(ln2(x))`. The residual stream is always `(B, T, C)` — each sub-layer returns a correction, never a replacement. This is why blocks stack with zero glue code.

**Why positional encoding?** Attention is permutation-equivariant: shuffle tokens in, shuffle outputs out. Adding `pos_emb[t]` before attention makes the same token id at position 0 and position 3 enter as different vectors, so Q/K/V differ and order becomes visible.

**Pre-norm vs post-norm.** Pre-norm (`x + f(ln(x))`) keeps the identity path clean — gradients flow unobstructed through the residual. Post-norm (`ln(x + f(x))`) normalizes after the addition, which can distort the residual signal in deep stacks. We use pre-norm.

**Attention vs MLP.** Attention moves information *between* tokens (cross-position). The MLP computes *per* token (same function applied independently to each position). Together they give the block both mixing and non-linear transformation.   