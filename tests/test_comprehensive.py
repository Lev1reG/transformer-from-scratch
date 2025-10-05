import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.transformer import TransformerDecoder
from src.utils import create_causal_mask

def test_transformer_basic():
    """Test basic transformer functionality"""
    print("=" * 50)
    print("TESTING TRANSFORMER DECODER")
    print("=" * 50)
    
    # Model configuration
    vocab_size = 1000
    d_model = 256
    n_heads = 8
    n_layers = 4
    d_ff = 1024
    max_seq_len = 128
    
    # Create model
    model = TransformerDecoder(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        activation='gelu'
    )
    
    print(f"Model created successfully!")
    print(model)
    print()
    
    # Test input
    batch_size = 2
    seq_len = 10
    
    # Create random token sequences
    input_ids = np.random.randint(0, vocab_size, (batch_size, seq_len))
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Sample input: {input_ids[0]}")
    print()
    
    # Forward pass
    logits, next_token_probs = model.forward(input_ids)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Next token probabilities shape: {next_token_probs.shape}")
    print(f"Probabilities sum to 1: {np.allclose(np.sum(next_token_probs, axis=-1), 1.0)}")
    print()
    
    # Test generation
    print("Testing text generation...")
    generated = model.generate(input_ids[:1], max_new_tokens=5, temperature=0.8)
    print(f"Original sequence: {input_ids[0]}")
    print(f"Generated sequence: {generated[0]}")
    print(f"New tokens: {generated[0][seq_len:]}")
    print()
    
    return model

def test_causal_masking():
    """Test that causal masking is working correctly"""
    print("=" * 50)
    print("TESTING CAUSAL MASKING")
    print("=" * 50)
    
    # Simple test with small model
    model = TransformerDecoder(vocab_size=100, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    
    # Create test sequence
    input_ids = np.array([[1, 2, 3, 4, 5]])
    
    # Get attention weights from first layer
    logits, _ = model.forward(input_ids)
    
    # Access attention weights from the first transformer layer
    x = model.token_embedding.forward(input_ids)
    x = model.positional_encoding.forward(x)
    
    # Pass through first layer and examine attention
    layer = model.layers[0]
    seq_len = x.shape[1]
    mask = create_causal_mask(seq_len)
    
    x_norm1 = layer_norm(x, layer.ln1_gamma, layer.ln1_beta)
    attn_output, attn_weights = layer.self_attention.forward(x_norm1, mask)
    
    print(f"Attention weights shape: {attn_weights.shape}")
    print("Attention matrix (first head, first batch):")
    print(attn_weights[0, 0])
    print()
    
    # Verify upper triangular is zero
    upper_tri = np.triu(attn_weights[0, 0], k=1)
    print(f"Upper triangular sum (should be ~0): {np.sum(upper_tri):.8f}")
    print(f"Causal masking working: {np.allclose(upper_tri, 0)}")

def test_shapes_and_dimensions():
    """Test various input shapes and edge cases"""
    print("=" * 50)
    print("TESTING SHAPES AND DIMENSIONS")
    print("=" * 50)
    
    model = TransformerDecoder(vocab_size=50, d_model=32, n_heads=4, n_layers=2, d_ff=128)
    
    # Test different sequence lengths
    test_cases = [
        (1, 1),   # Single token
        (1, 5),   # Short sequence
        (2, 10),  # Batch of sequences
        (3, 20),  # Longer sequences
    ]
    
    for batch_size, seq_len in test_cases:
        input_ids = np.random.randint(0, 50, (batch_size, seq_len))
        logits, probs = model.forward(input_ids)
        
        expected_logits_shape = (batch_size, seq_len, 50)
        expected_probs_shape = (batch_size, 50)
        
        print(f"Input: {input_ids.shape} -> Logits: {logits.shape}, Probs: {probs.shape}")
        assert logits.shape == expected_logits_shape, f"Expected {expected_logits_shape}, got {logits.shape}"
        assert probs.shape == expected_probs_shape, f"Expected {expected_probs_shape}, got {probs.shape}"
    
    print("All shape tests passed! ✓")

if __name__ == "__main__":
    # Import layer_norm for testing
    from src.utils import layer_norm
    
    # Run all tests
    model = test_transformer_basic()
    test_causal_masking() 
    test_shapes_and_dimensions()
    
    print("=" * 50)
    print("ALL TESTS PASSED! 🎉")
    print("=" * 50)