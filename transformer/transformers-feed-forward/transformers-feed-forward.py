import torch
import torch.nn.functional as F


def feed_forward(x: torch.Tensor, 
                 W1: torch.Tensor, 
                 b1: torch.Tensor,
                 W2: torch.Tensor, 
                 b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    
    """
    h = F.linear(x, W1.T, b1) # does x@W.T + b1 internally, fused matrix multiplication + bias
    h = F.relu(h, inplace = True)  # avoids allocating another tensor
    return F.linear(h, W2.T, b2)