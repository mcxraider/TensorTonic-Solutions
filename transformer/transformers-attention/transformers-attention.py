import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q: torch.Tensor, 
                                 K: torch.Tensor, 
                                 V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    d_model = Q.size(-1)
    attention_scores = Q @ K.transpose(-2, -1) # cannot use .T because vectors go into 4d

    return F.softmax((attention_scores/math.sqrt(d_model)), dim = -1)@V