import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse

SINGLE_HEAD_CHOICE = "single_head"
MULTI_HEAD_CHOICE = "multi_head"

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

class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.d_k = n_embd // n_head  # C / h

        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self._weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h, d_k = self.n_head, self.d_k

        # Project: (B, T, C)
        Q, K, V = self.q(x), self.k(x), self.v(x)

        # Split into heads: (B, T, C) → (B, h, T, d_k)
        Q = Q.view(B, T, h, d_k).transpose(1, 2)
        K = K.view(B, T, h, d_k).transpose(1, 2)
        V = V.view(B, T, h, d_k).transpose(1, 2)

        # Scaled dot-product per head: (B, h, T, T)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

        # Causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # (B, h, T, T)
        self._weights = weights

        # Weighted sum: (B, h, T, d_k)
        out = weights @ V

        # Concat heads: (B, h, T, d_k) → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        return self.out_proj(out)



def main() -> None:
    parser = argparse.ArgumentParser(
        prog="Attention experiment with mini gpt"
    )
    parser.add_argument("--type", choices=[SINGLE_HEAD_CHOICE, MULTI_HEAD_CHOICE], default=SINGLE_HEAD_CHOICE, type=str)
    args = parser.parse_args()
    attention_type = args.type

    torch.manual_seed(0)

    if attention_type == SINGLE_HEAD_CHOICE:
        model = CausalSelfAttention(n_embd=8, d_k=4)
    else:
        model = MultiHeadCausalSelfAttention(n_embd=8, n_head=4)
    x = torch.randn(2, 5, 8)

    out = model(x)
    w = model._weights

    print(f"input   {tuple(x.shape)}")
    print(f"output  {tuple(out.shape)}")
    print(f"weights {tuple(w.shape)}")

    if attention_type == SINGLE_HEAD_CHOICE:
        print(f"\nweights[0] (batch 0):")   
        print(w[0].round(decimals=3))
    else:
        print(f"\nweights[0, 0] (batch 0, head 0):")
        print(w[0, 0].round(decimals=3))
    
    print(f"\nrow sums (should all be 1.0):")
    print(w.sum(dim=-1))
    print(f"\nabove-diagonal entries (should all be 0):")
    T = 5
    triu = torch.triu(torch.ones(T, T), diagonal=1).bool()

    if attention_type == SINGLE_HEAD_CHOICE:
        print(w[:, triu].unique())
    else:
        print(w[:, :, triu].unique())

    # Causality check: change a future token, earlier outputs must be identical
    x2 = x.clone()
    x2[0, 4] = torch.randn(8)  # perturb last token of batch 0
    out2 = model(x2)
    print(f"\ncausality: max |Δ| in positions 0–3 after perturbing pos 4:")
    print(f"  {(out[0, :4] - out2[0, :4]).abs().max().item():.2e}  (should be ~0)")


if __name__ == "__main__":
    main()   