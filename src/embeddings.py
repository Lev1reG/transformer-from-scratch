import numpy as np
from .utils import init_weights

class TokenEmbedding:
    """Token embedding layer that converts token IDs to dense vectors"""
    
    def __init__(self, vocab_size, d_model):
        """
        Args:
            vocab_size: Size of vocabulary
            d_model: Embedding dimension
        """
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Initialize embedding matrix
        self.embedding = init_weights((vocab_size, d_model), method='normal')
    
    def forward(self, input_ids):
        """
        Forward pass
        
        Args:
            input_ids: [batch_size, seq_len] token indices
        
        Returns:
            embeddings: [batch_size, seq_len, d_model]
        """
        # Simple lookup
        embeddings = self.embedding[input_ids]
        
        # Scale embeddings (as done in original Transformer)
        embeddings = embeddings * np.sqrt(self.d_model)
        
        return embeddings

class PositionalEncoding:
    """Sinusoidal positional encoding"""
    
    def __init__(self, max_seq_len, d_model):
        """
        Args:
            max_seq_len: Maximum sequence length
            d_model: Model dimension
        """
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        
        # Pre-compute positional encodings
        self.pe = self._create_positional_encoding()
    
    def _create_positional_encoding(self):
        """
        Create sinusoidal positional encoding matrix
        
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        """
        pe = np.zeros((self.max_seq_len, self.d_model))
        
        # Position indices
        position = np.arange(0, self.max_seq_len).reshape(-1, 1)  # [max_seq_len, 1]
        
        # Compute the div_term: 10000^(2i/d_model) for i in [0, d_model/2)
        div_term = np.exp(
            np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model)
        )  # [d_model/2]
        
        # Apply sin to even indices
        pe[:, 0::2] = np.sin(position * div_term)
        
        # Apply cos to odd indices
        if self.d_model % 2 == 1:
            # Handle odd d_model
            pe[:, 1::2] = np.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = np.cos(position * div_term)
        
        return pe
    
    def forward(self, x):
        """
        Add positional encoding to input embeddings
        
        Args:
            x: [batch_size, seq_len, d_model] input embeddings
        
        Returns:
            x + positional encoding
        """
        seq_len = x.shape[1]
        
        # Add positional encoding (broadcast across batch dimension)
        return x + self.pe[:seq_len]  # [batch_size, seq_len, d_model]

class LearnedPositionalEncoding:
    """Alternative: Learned positional encoding (bonus feature)"""
    
    def __init__(self, max_seq_len, d_model):
        """
        Args:
            max_seq_len: Maximum sequence length
            d_model: Model dimension
        """
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        
        # Initialize learnable positional embeddings
        self.pe = init_weights((max_seq_len, d_model), method='normal')
    
    def forward(self, x):
        """
        Add learned positional encoding to input embeddings
        
        Args:
            x: [batch_size, seq_len, d_model] input embeddings
        
        Returns:
            x + learned positional encoding
        """
        seq_len = x.shape[1]
        return x + self.pe[:seq_len]