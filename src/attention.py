import numpy as np
from .utils import softmax, init_weights, create_causal_mask

class ScaledDotProductAttention:
    """Core scaled dot-product attention mechanism"""
    
    def __init__(self, d_k):
        """
        Args:
            d_k: Dimension of key vectors (for scaling)
        """
        self.d_k = d_k
        self.scale = 1.0 / np.sqrt(d_k)
    
    def forward(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention
        
        Attention(Q,K,V) = softmax(QK^T / √d_k)V
        
        Args:
            Q: Query matrix [batch, n_heads, seq_len, d_k]
            K: Key matrix [batch, n_heads, seq_len, d_k] 
            V: Value matrix [batch, n_heads, seq_len, d_k]
            mask: Attention mask [seq_len, seq_len] (optional)
        
        Returns:
            output: [batch, n_heads, seq_len, d_k]
            attention_weights: [batch, n_heads, seq_len, seq_len]
        """
        # Compute attention scores: Q @ K^T
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2))  # [batch, n_heads, seq_len, seq_len]
        
        # Scale by √d_k
        scores = scores * self.scale
        
        # Apply mask if provided (for causal attention)
        if mask is not None:
            # Add large negative value to masked positions
            scores = scores + (mask * -1e9)
        
        # Apply softmax to get attention weights
        attention_weights = softmax(scores, axis=-1)
        
        # Apply attention to values: attention_weights @ V
        output = np.matmul(attention_weights, V)  # [batch, n_heads, seq_len, d_k]
        
        return output, attention_weights

class MultiHeadAttention:
    """Multi-head self-attention mechanism"""
    
    def __init__(self, d_model, n_heads):
        """
        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
        """
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Dimension per head
        
        # Linear projections for Q, K, V
        self.W_q = init_weights((d_model, d_model), method='xavier')
        self.W_k = init_weights((d_model, d_model), method='xavier')
        self.W_v = init_weights((d_model, d_model), method='xavier')
        
        # Output projection
        self.W_o = init_weights((d_model, d_model), method='xavier')
        
        # Attention mechanism
        self.attention = ScaledDotProductAttention(self.d_k)
    
    def forward(self, x, mask=None):
        """
        Multi-head self-attention forward pass
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Causal mask [seq_len, seq_len] (optional)
        
        Returns:
            output: [batch_size, seq_len, d_model]
            attention_weights: [batch_size, n_heads, seq_len, seq_len]
        """
        batch_size, seq_len, d_model = x.shape
        
        # 1. Linear projections for Q, K, V
        Q = np.dot(x, self.W_q)  # [batch, seq_len, d_model]
        K = np.dot(x, self.W_k)  # [batch, seq_len, d_model]
        V = np.dot(x, self.W_v)  # [batch, seq_len, d_model]
        
        # 2. Reshape for multi-head attention
        # Split into multiple heads: [batch, seq_len, n_heads, d_k]
        Q = Q.reshape(batch_size, seq_len, self.n_heads, self.d_k)
        K = K.reshape(batch_size, seq_len, self.n_heads, self.d_k)
        V = V.reshape(batch_size, seq_len, self.n_heads, self.d_k)
        
        # Transpose to: [batch, n_heads, seq_len, d_k]
        Q = Q.transpose(0, 2, 1, 3)
        K = K.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)
        
        # 3. Apply scaled dot-product attention
        attention_output, attention_weights = self.attention.forward(Q, K, V, mask)
        # attention_output: [batch, n_heads, seq_len, d_k]
        # attention_weights: [batch, n_heads, seq_len, seq_len]
        
        # 4. Concatenate heads
        # Transpose back: [batch, seq_len, n_heads, d_k]
        attention_output = attention_output.transpose(0, 2, 1, 3)
        
        # Reshape to concatenate: [batch, seq_len, d_model]
        attention_output = attention_output.reshape(batch_size, seq_len, d_model)
        
        # 5. Final linear projection
        output = np.dot(attention_output, self.W_o)  # [batch, seq_len, d_model]
        
        return output, attention_weights
    
    def get_attention_weights(self):
        """Return the last computed attention weights for visualization"""
        return getattr(self, '_last_attention_weights', None)

class CausalMultiHeadAttention(MultiHeadAttention):
    """Multi-head attention with causal masking built-in"""
    
    def forward(self, x):
        """
        Forward pass with automatic causal masking
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
        
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        seq_len = x.shape[1]
        
        # Create causal mask
        mask = create_causal_mask(seq_len)
        
        # Call parent forward with mask
        output, attention_weights = super().forward(x, mask)
        
        # Store attention weights for visualization
        self._last_attention_weights = attention_weights
        
        return output