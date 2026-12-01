import torch

def layer_norm(x: torch.Tensor, 
               gamma: torch.Tensor, 
               beta: torch.Tensor, 
               eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    mu = x.mean(dim=-1, keepdim=True)  # Mean across embedding dimension
    # When you specify dim, you're telling PyTorch which dimension to eliminate, not which dimension to group by.
    var = x.var(dim=-1, correction=0, keepdim=True)
# Population variance: divides by N instead of N-1
    return gamma * ((x-mu)/torch.sqrt(var + eps)) + beta
