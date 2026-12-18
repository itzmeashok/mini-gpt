import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_gpt.attention import MultiHeadCausalSelfAttention


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_embd: int):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"
        positions = torch.arange(T, device=idx.device)
        return self.tok_emb(idx) + self.pos_emb(positions)  # (B, T, C)


class MLP(nn.Module):
    def __init__(self, n_embd: int, n_inner: int):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, n_inner)
        self.fc2 = nn.Linear(n_inner, n_embd)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_inner: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadCausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, n_inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual #1
        x = x + self.mlp(self.ln2(x))    # residual #2
        return x


def main() -> None:
    torch.manual_seed(0)

    B, T, C, h = 2, 4, 8, 2
    vocab_size, block_size = 16, 8

    emb = TokenEmbedding(vocab_size, block_size, C)
    block = Block(C, n_head=h, n_inner=32)

    idx = torch.randint(0, vocab_size, (B, T))
    x = emb(idx)
    out = block(x)

    print(f"idx     {tuple(idx.shape)}  (integers)")
    print(f"emb     {tuple(x.shape)}")
    print(f"block   {tuple(out.shape)}")
    print(f"\nposition-sensitivity (same token at pos 0 vs pos 3):")
    tok = torch.tensor([[3, 3, 3, 3]])
    e = emb(tok)
    print(f"  ||e[0,0] - e[0,3]|| = {(e[0,0] - e[0,3]).norm().item():.4f}  (should be > 0)")

    # Causality
    block.eval()
    x2 = x.clone()
    x2[:, -1] += 10.0
    out2 = block(x2)
    print(f"\ncausality: max |Δ| in positions 0–2 after perturbing pos 3:")
    print(f"  {(out[:, :-1] - out2[:, :-1]).abs().max().item():.2e}  (should be ~0)")


if __name__ == "__main__":
    main()   