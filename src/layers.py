import numpy as np
from .utils import layer_norm, gelu, relu, init_weights
from .attention import MultiHeadAttention, create_causal_mask

class FeedForward:
    """Position-wise Feed-Forward Network"""
    
    def __init__(self, d_model, d_ff, activation='gelu', dropout_rate=0.0):
        """
        Args:
            d_model: Model dimension (input/output size)
            d_ff: Hidden dimension in feed-forward network
            activation: Activation function ('gelu', 'relu')
            dropout_rate: Dropout rate (not implemented in this basic version)
        """
        self.d_model = d_model
        self.d_ff = d_ff
        self.activation = activation
        
        # Two linear layers: d_model -> d_ff -> d_model
        self.W1 = init_weights((d_model, d_ff), method='xavier')  # First layer
        self.b1 = np.zeros(d_ff)                                 # First bias
        
        self.W2 = init_weights((d_ff, d_model), method='xavier')  # Second layer  
        self.b2 = np.zeros(d_model)                              # Second bias
        
        # Choose activation function
        if activation == 'gelu':
            self.act_fn = gelu
        elif activation == 'relu':
            self.act_fn = relu
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    
    def forward(self, x):
        """
        Forward pass: x -> Linear -> Activation -> Linear
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
        
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        # First linear layer
        hidden = np.dot(x, self.W1) + self.b1  # [batch, seq_len, d_ff]
        
        # Activation
        hidden = self.act_fn(hidden)
        
        # Second linear layer
        output = np.dot(hidden, self.W2) + self.b2  # [batch, seq_len, d_model]
        
        return output

class TransformerLayer:
    """Single Transformer decoder layer with causal self-attention"""
    
    def __init__(self, d_model, n_heads, d_ff, activation='gelu'):
        """
        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            activation: Activation function for FFN
        """
        self.d_model = d_model
        
        # Multi-head self-attention
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        
        # Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, activation)
        
        # Layer normalization parameters (learnable)
        # Pre-norm style: LayerNorm -> Attention/FFN -> Residual
        self.ln1_gamma = np.ones(d_model)   # Scale for first layer norm
        self.ln1_beta = np.zeros(d_model)   # Shift for first layer norm
        
        self.ln2_gamma = np.ones(d_model)   # Scale for second layer norm  
        self.ln2_beta = np.zeros(d_model)   # Shift for second layer norm
    
    def forward(self, x):
        """
        Forward pass with pre-norm architecture:
        x -> LayerNorm -> MultiHeadAttention -> Residual -> LayerNorm -> FFN -> Residual
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
        
        Returns:
            output: [batch_size, seq_len, d_model]
        """
        seq_len = x.shape[1]
        
        # Create causal mask for this sequence length
        mask = create_causal_mask(seq_len)
        
        # 1. Pre-norm + Multi-head self-attention + Residual
        x_norm1 = layer_norm(x, self.ln1_gamma, self.ln1_beta)
        attn_output, _ = self.self_attention.forward(x_norm1, mask)
        x = x + attn_output  # Residual connection
        
        # 2. Pre-norm + Feed-forward + Residual  
        x_norm2 = layer_norm(x, self.ln2_gamma, self.ln2_beta)
        ffn_output = self.feed_forward.forward(x_norm2)
        x = x + ffn_output  # Residual connection
        
        return x

class OutputLayer:
    """Final output layer: projects to vocabulary and applies softmax"""
    
    def __init__(self, d_model, vocab_size, tie_weights=False, token_embedding=None):
        """
        Args:
            d_model: Model dimension
            vocab_size: Vocabulary size
            tie_weights: Whether to tie weights with token embedding (bonus feature)
            token_embedding: Token embedding layer (if tie_weights=True)
        """
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.tie_weights = tie_weights
        
        if tie_weights and token_embedding is not None:
            # Use transposed token embedding weights (weight tying)
            self.W = token_embedding.embedding.T  # [d_model, vocab_size]
        else:
            # Initialize separate output weights
            self.W = init_weights((d_model, vocab_size), method='xavier')
        
        self.b = np.zeros(vocab_size)  # Output bias
    
    def forward(self, x):
        """
        Project to vocabulary size
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        # Linear projection to vocabulary size
        logits = np.dot(x, self.W) + self.b  # [batch, seq_len, vocab_size]
        
        return logits