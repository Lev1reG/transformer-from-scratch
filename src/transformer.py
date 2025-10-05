import numpy as np
from .embeddings import TokenEmbedding, PositionalEncoding
from .layers import TransformerLayer, OutputLayer
from .utils import softmax

class TransformerDecoder:
    """
    Decoder-only Transformer (GPT-style) implementation
    
    Architecture:
    Input -> Token Embedding -> Positional Encoding -> 
    [TransformerLayer x N] -> Output Layer -> Logits/Probabilities
    """
    
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, 
                 max_seq_len=512, activation='gelu', tie_weights=False):
        """
        Initialize Transformer Decoder
        
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension (embedding size)
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ff: Feed-forward hidden dimension
            max_seq_len: Maximum sequence length
            activation: Activation function ('gelu' or 'relu')
            tie_weights: Whether to tie input/output embeddings (bonus)
        """
        # Model configuration
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.activation = activation
        self.tie_weights = tie_weights
        
        # Validate configuration
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        # Initialize components
        self._build_model()
    
    def _build_model(self):
        """Build all model components"""
        
        # 1. Token Embedding
        self.token_embedding = TokenEmbedding(self.vocab_size, self.d_model)
        
        # 2. Positional Encoding  
        self.positional_encoding = PositionalEncoding(self.max_seq_len, self.d_model)
        
        # 3. Transformer Layers
        self.layers = []
        for i in range(self.n_layers):
            layer = TransformerLayer(
                d_model=self.d_model,
                n_heads=self.n_heads, 
                d_ff=self.d_ff,
                activation=self.activation
            )
            self.layers.append(layer)
        
        # 4. Final layer normalization (post-norm on output)
        self.final_ln_gamma = np.ones(self.d_model)
        self.final_ln_beta = np.zeros(self.d_model)
        
        # 5. Output Layer
        self.output_layer = OutputLayer(
            d_model=self.d_model,
            vocab_size=self.vocab_size,
            tie_weights=self.tie_weights,
            token_embedding=self.token_embedding if self.tie_weights else None
        )
    
    def forward(self, input_ids):
        """
        Forward pass of the Transformer
        
        Args:
            input_ids: Token indices [batch_size, seq_len]
        
        Returns:
            logits: Raw output scores [batch_size, seq_len, vocab_size]
            next_token_probs: Softmax probabilities for next token [batch_size, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Validate sequence length
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}")
        
        # 1. Token Embedding
        x = self.token_embedding.forward(input_ids)  # [batch, seq_len, d_model]
        
        # 2. Add Positional Encoding
        x = self.positional_encoding.forward(x)      # [batch, seq_len, d_model]
        
        # 3. Pass through Transformer layers
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)                     # [batch, seq_len, d_model]
        
        # 4. Final layer normalization
        from .utils import layer_norm
        x = layer_norm(x, self.final_ln_gamma, self.final_ln_beta)
        
        # 5. Output projection to vocabulary
        logits = self.output_layer.forward(x)        # [batch, seq_len, vocab_size]
        
        # 6. Get next token probabilities (last position)
        next_token_logits = logits[:, -1, :]         # [batch, vocab_size]
        next_token_probs = softmax(next_token_logits) # [batch, vocab_size]
        
        return logits, next_token_probs
    
    def generate(self, input_ids, max_new_tokens=20, temperature=1.0, top_k=None):
        """
        Generate text by sampling from the model
        
        Args:
            input_ids: Starting tokens [batch_size, seq_len]  
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Only consider top-k most likely tokens
        
        Returns:
            generated_ids: Generated token sequence [batch_size, seq_len + max_new_tokens]
        """
        generated_ids = input_ids.copy()
        
        for _ in range(max_new_tokens):
            # Get predictions for current sequence
            _, next_token_probs = self.forward(generated_ids)  # [batch, vocab_size]
            
            # Apply temperature
            if temperature != 1.0:
                next_token_probs = next_token_probs ** (1.0 / temperature)
                next_token_probs = next_token_probs / np.sum(next_token_probs, axis=-1, keepdims=True)
            
            # Apply top-k filtering
            if top_k is not None:
                # Get top-k indices
                top_k_indices = np.argsort(next_token_probs, axis=-1)[:, -top_k:]
                
                # Create mask for top-k
                mask = np.zeros_like(next_token_probs)
                np.put_along_axis(mask, top_k_indices, 1, axis=-1)
                
                # Zero out non-top-k probabilities
                next_token_probs = next_token_probs * mask
                next_token_probs = next_token_probs / np.sum(next_token_probs, axis=-1, keepdims=True)
            
            # Sample next token
            next_token = self._sample_from_probs(next_token_probs)  # [batch, 1]
            
            # Append to sequence
            generated_ids = np.concatenate([generated_ids, next_token], axis=1)
            
            # Stop if sequence becomes too long
            if generated_ids.shape[1] >= self.max_seq_len:
                break
        
        return generated_ids
    
    def _sample_from_probs(self, probs):
        """
        Sample token indices from probability distribution
        
        Args:
            probs: Probability distribution [batch_size, vocab_size]
        
        Returns:
            sampled_tokens: Sampled token indices [batch_size, 1]
        """
        batch_size = probs.shape[0]
        sampled_tokens = np.zeros((batch_size, 1), dtype=int)
        
        for i in range(batch_size):
            # Sample from multinomial distribution
            sampled_tokens[i, 0] = np.random.choice(self.vocab_size, p=probs[i])
        
        return sampled_tokens
    
    def get_num_parameters(self):
        """Calculate total number of parameters"""
        total_params = 0
        
        # Token embedding
        total_params += self.vocab_size * self.d_model
        
        # Transformer layers
        for _ in range(self.n_layers):
            # Multi-head attention: Q, K, V, O projections
            total_params += 4 * (self.d_model * self.d_model)
            
            # FFN: two linear layers
            total_params += self.d_model * self.d_ff + self.d_ff * self.d_model
            total_params += self.d_ff + self.d_model  # biases
            
            # Layer norm parameters (2 sets per layer)
            total_params += 2 * (2 * self.d_model)
        
        # Final layer norm
        total_params += 2 * self.d_model
        
        # Output layer (if not tied)
        if not self.tie_weights:
            total_params += self.d_model * self.vocab_size + self.vocab_size
        
        return total_params
    
    def __str__(self):
        """String representation of the model"""
        return f"""TransformerDecoder(
    vocab_size={self.vocab_size},
    d_model={self.d_model},
    n_heads={self.n_heads},
    n_layers={self.n_layers},
    d_ff={self.d_ff},
    max_seq_len={self.max_seq_len},
    activation='{self.activation}',
    tie_weights={self.tie_weights},
    total_parameters={self.get_num_parameters():,}
)"""