import torch
import torch.nn as nn
import math

def create_embedding_layer(vocab_size: int, d_model: int) -> nn.Embedding:
    """
    Returns an embedding layer with the requested dimensions.
    """
    # creating the embeding matrix with row and cols
    embedding_matrix = nn.Embedding(
        num_embeddings=vocab_size,
        embedding_dim=d_model
    )
    return embedding_matrix
    

def embed_tokens(embedding: nn.Embedding, tokens: torch.Tensor, d_model: int) -> torch.Tensor:
    """
    Returns scaled token embeddings.
    """
    # matrix map token to embedding vector, do the lookup with embedding()
    token_embeddings = embedding(tokens)
    
    # matrix normalise embedding by the scale
    scale = math.sqrt(d_model)
    token_embeddings = token_embeddings * scale
    
    # return with ensuring that to float32
    return token_embeddings.to(torch.float32)
    
    