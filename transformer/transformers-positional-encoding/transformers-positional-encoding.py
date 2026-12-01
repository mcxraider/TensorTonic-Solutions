import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    positional_embedding = torch.zeros(seq_length, d_model)
    positions = torch.arange(seq_length).unsqueeze(1)

    # even
    even_indices = torch.arange(0, d_model, 2)
    even_denom = 10000**(even_indices/d_model)
    positional_embedding[:, 0::2] = torch.sin(positions/even_denom)

    # odd
    odd_indices = torch.arange(1, d_model, 2)
    positional_embedding[:, 1::2] = torch.cos(positions/even_denom)
    

    return positional_embedding