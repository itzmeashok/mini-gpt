import torch
from mini_gpt.attention import CausalSelfAttention, MultiHeadCausalSelfAttention


def test_single_head_output_shape():
    B, T, C, d_k = 2, 5, 8, 4
    model = CausalSelfAttention(n_embd=C, d_k=d_k)
    out = model(torch.randn(B, T, C))
    assert out.shape == (B, T, d_k)


def test_single_head_rows_sum_to_one():
    model = CausalSelfAttention(n_embd=8, d_k=4)
    model(torch.randn(2, 5, 8))
    assert torch.allclose(model._weights.sum(dim=-1), torch.ones(2, 5), atol=1e-6)


def test_single_head_above_diagonal_zero():
    T = 5
    model = CausalSelfAttention(n_embd=8, d_k=4)
    model(torch.randn(2, T, 8))
    triu = torch.triu(torch.ones(T, T), diagonal=1).bool()
    assert (model._weights[:, triu] == 0).all()


def test_single_head_causality():
    model = CausalSelfAttention(n_embd=8, d_k=4)
    x = torch.randn(2, 5, 8)
    out = model(x)
    x2 = x.clone()
    x2[0, 4] = torch.randn(8)
    out2 = model(x2)
    assert torch.equal(out[0, :4], out2[0, :4])

def test_multi_head_output_shape():
    B, T, C, h = 2, 5, 8, 4
    model = MultiHeadCausalSelfAttention(n_embd=C, n_head=h)
    out = model(torch.randn(B, T, C))
    assert out.shape == (B, T, C)


def test_multi_head_rows_sum_to_one():
    model = MultiHeadCausalSelfAttention(n_embd=8, n_head=4)
    model(torch.randn(2, 5, 8))
    assert torch.allclose(model._weights.sum(dim=-1), torch.ones(2, 4, 5), atol=1e-6)


def test_multi_head_above_diagonal_zero():
    T = 5
    model = MultiHeadCausalSelfAttention(n_embd=8, n_head=4)
    model(torch.randn(2, T, 8))
    triu = torch.triu(torch.ones(T, T), diagonal=1).bool()
    assert (model._weights[:, :, triu] == 0).all()


def test_multi_head_causality():
    model = MultiHeadCausalSelfAttention(n_embd=8, n_head=4)
    x = torch.randn(2, 5, 8)
    out = model(x)
    x2 = x.clone()
    x2[0, 4] = torch.randn(8)
    out2 = model(x2)
    assert torch.equal(out[0, :4], out2[0, :4])
