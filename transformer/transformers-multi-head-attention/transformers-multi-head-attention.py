import torch
import torch.nn.functional as F

def multi_head_attention(Q: torch.Tensor, 
                         K: torch.Tensor, 
                         V: torch.Tensor,
                         W_q: torch.Tensor, 
                         W_k: torch.Tensor, 
                         W_v: torch.Tensor,
                         W_o: torch.Tensor, 
                         num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    B, Lq, _ = Q.shape
    Lk = K.size(1)
    
    d_model = W_q.size(-1)
    d_head = d_model // num_heads


    # 1. Linear projections
    Q = Q @ W_q
    K = K @ W_k
    V = V @ W_v
    
    # split along column axis first
    Q = Q.reshape(B, Lq, num_heads, d_head).transpose(1, 2)
    K = K.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    V = V.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    
    # calculate per head attention scores
    scores = (Q @ K.transpose(-2, -1)) / (d_head ** 0.5)

    heads = F.softmax(scores, dim=-1) @ V

    # 4. Concatenate heads
    heads = heads.transpose(1, 2).reshape(B, Lq, d_model)

    # 5. Output projection
    return heads @ W_o
