import torch
from mini_gpt.attention import CausalSelfAttention


def test_output_shape():
    model = CausalSelfAttention(n_embd=8, d_k=4)
    x = torch.randn(2, 5, 8)
    out = model(x)
    assert out.shape == (2, 5, 4), f"got {out.shape}"


def test_rows_sum_to_one():
    model = CausalSelfAttention(n_embd=8, d_k=4)
    model(torch.randn(2, 5, 8))
    row_sums = model._weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(2, 5), atol=1e-6)


def test_above_diagonal_is_zero():
    T = 5
    model = CausalSelfAttention(n_embd=8, d_k=4)
    model(torch.randn(2, T, 8))
    triu_mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
    assert (model._weights[:, triu_mask] == 0).all()   