import torch
import torch.nn.functional as F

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
    normalised_vector = gamma * ((x-mu)/ torch.sqrt(var + eps)) + beta
    return normalised_vector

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

    d_model = Q.size(-1)
    d_head = d_model// num_heads

    # project to Q, K, V
    Q = Q@W_q
    K = K@W_k
    V = V@W_v

    # split into heads
    Q = Q.reshape(B, Lq, num_heads, d_head).transpose(1, 2)
    K = K.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    V = V.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    
    # calculate attention scores
    head_scores = F.softmax((Q@K.transpose(-2,-1))/ d_head**0.5, dim=-1) @ V

    # concatenate
    H = head_scores.transpose(1, 2).reshape(B, Lq, d_model)
    return H@W_o

    

def feed_forward(x: torch.Tensor,
                 W1: torch.Tensor, 
                 b1: torch.Tensor,
                 W2: torch.Tensor,
                 b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    h = F.linear(x, W1.T, b1)
    h = F.relu(h, inplace = True) # inplace
    return F.linear(h, W2.T, b2)

def encoder_block(x: torch.Tensor, 
                  W_q: torch.Tensor,
                  W_k: torch.Tensor,
                  W_v: torch.Tensor,
                  W_o: torch.Tensor, 
                  W1: torch.Tensor, 
                  b1: torch.Tensor,
                  W2: torch.Tensor, 
                  b2: torch.Tensor, 
                  gamma1: torch.Tensor,
                  beta1: torch.Tensor,
                  gamma2: torch.Tensor, 
                  beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    mha_output = multi_head_attention(x, x, x, W_q, W_k, W_v, W_o, num_heads)
    mha_output += x # residual connections
    normalised_mha = layer_norm(mha_output, gamma1, beta1)
    ffn_output = feed_forward(normalised_mha, W1, b1, W2, b2)
    ffn_output += normalised_mha
    normalised_ffn = layer_norm(ffn_output, gamma2, beta2)
    return normalised_ffn