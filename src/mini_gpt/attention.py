import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, d_k: int):
        super().__init__()
        self.d_k = d_k
        self.q = nn.Linear(n_embd, d_k, bias=False)
        self.k = nn.Linear(n_embd, d_k, bias=False)
        self.v = nn.Linear(n_embd, d_k, bias=False)
        self._weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        Q, K, V = self.q(x), self.k(x), self.v(x)

        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)

        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        self._weights = weights
        return weights @ V


def main():
    torch.manual_seed(0)
    model = CausalSelfAttention(n_embd=8, d_k=4)
    x = torch.randn(2, 5, 8)

    out = model(x)
    w = model._weights

    print(f"input   {tuple(x.shape)}")
    print(f"output  {tuple(out.shape)}")
    print(f"weights {tuple(w.shape)}")
    print(f"\nweights[0] (batch 0):")
    print(w[0].round(decimals=3))
    print(f"\nrow sums (should all be 1.0):")
    print(w.sum(dim=-1))
    print(f"\nabove-diagonal entries (should all be 0):")
    T = 5
    triu = torch.triu(torch.ones(T, T), diagonal=1).bool()
    print(w[:, triu].unique())

    # Causality check: change a future token, earlier outputs must be identical
    x2 = x.clone()
    x2[0, 4] = torch.randn(8)  # perturb last token of batch 0
    out2 = model(x2)
    print(f"\ncausality: max |Δ| in positions 0–3 after perturbing pos 4:")
    print(f"  {(out[0, :4] - out2[0, :4]).abs().max().item():.2e}  (should be ~0)")


if __name__ == "__main__":
    main()   