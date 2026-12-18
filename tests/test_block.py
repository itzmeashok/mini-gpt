import torch
from mini_gpt.block import TokenEmbedding, Block


def _make():
    B, T, C, h = 2, 4, 8, 2
    vocab_size, block_size = 16, 8
    torch.manual_seed(0)
    emb = TokenEmbedding(vocab_size, block_size, C)
    block = Block(C, n_head=h, n_inner=32)
    idx = torch.randint(0, vocab_size, (B, T))
    return B, T, C, emb, block, idx


def test_block_output_shape():
    B, T, C, emb, block, idx = _make()
    out = block(emb(idx))
    assert out.shape == (B, T, C)


def test_position_sensitivity():
    """Same token at different positions → different embedding vectors."""
    B, T, C, emb, block, idx = _make()
    tok = torch.tensor([[5, 5, 5, 5]])
    e = emb(tok)
    assert not torch.allclose(e[0, 0], e[0, 3], atol=1e-6)


def test_block_causality():
    B, T, C, emb, block, idx = _make()
    block.eval()  # disable dropout if any
    x = emb(idx)
    out = block(x)

    x2 = x.clone()
    x2[:, -1] += 10.0
    out2 = block(x2)

    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)   