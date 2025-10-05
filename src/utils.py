import numpy as np

def softmax(x, axis=-1):
    """
    Numerically stable softmax implementation
    
    Args:
        x: Input array
        axis: Axis along which to compute softmax
    
    Returns:
        Softmax probabilities
    """
    # Subtract max for numerical stability
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def layer_norm(x, gamma=None, beta=None, eps=1e-6):
    """
    Layer normalization
    
    Args:
        x: Input tensor [batch, seq_len, d_model]
        gamma: Scale parameter (learnable)
        beta: Shift parameter (learnable)
        eps: Small constant for numerical stability
    
    Returns:
        Normalized tensor
    """
    # Compute mean and variance along the last dimension
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    
    # Normalize
    x_norm = (x - mean) / np.sqrt(var + eps)
    
    # Apply learnable parameters if provided
    if gamma is not None:
        x_norm = x_norm * gamma
    if beta is not None:
        x_norm = x_norm + beta
    
    return x_norm

def create_causal_mask(seq_len):
    """
    Create causal mask to prevent attention to future positions
    
    Args:
        seq_len: Sequence length
    
    Returns:
        mask: [seq_len, seq_len] with 0s for allowed positions, 1s for masked
    """
    # Upper triangular matrix (excluding diagonal)
    mask = np.triu(np.ones((seq_len, seq_len)), k=1)
    return mask

def gelu(x):
    """
    GELU activation function
    GELU(x) = x * Φ(x) where Φ(x) is the CDF of standard normal distribution
    Approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    """
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def relu(x):
    """ReLU activation function"""
    return np.maximum(0, x)

def init_weights(shape, method='xavier'):
    """
    Initialize weights using different methods
    
    Args:
        shape: Shape of weight matrix
        method: Initialization method ('xavier', 'he', 'normal')
    
    Returns:
        Initialized weights
    """
    if method == 'xavier':
        # Xavier/Glorot initialization
        fan_in, fan_out = shape[0], shape[1]
        limit = np.sqrt(6 / (fan_in + fan_out))
        return np.random.uniform(-limit, limit, shape)
    elif method == 'he':
        # He initialization (good for ReLU)
        fan_in = shape[0]
        std = np.sqrt(2 / fan_in)
        return np.random.normal(0, std, shape)
    else:
        # Standard normal initialization
        return np.random.normal(0, 0.02, shape)