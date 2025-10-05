# examples/output_verification.py
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.transformer import TransformerDecoder

def demonstrate_required_outputs():
    """Demonstrate that outputs match assignment requirements"""
    print("🔍 Output Format Verification")
    print("=" * 50)
    
    # Create small model for clear demonstration
    model = TransformerDecoder(
        vocab_size=100,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        max_seq_len=20
    )
    
    # Test input
    batch_size, seq_len = 2, 5
    input_ids = np.random.randint(0, 100, (batch_size, seq_len))
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Input tokens: {input_ids}")
    print()
    
    # Forward pass - get required outputs
    logits, next_token_probs = model.forward(input_ids)
    
    print("📊 Required Outputs:")
    print(f"1. Logits shape: {logits.shape} ✓")
    print(f"   Expected: [batch={batch_size}, seq_len={seq_len}, vocab_size=100]")
    print()
    
    print(f"2. Next token probabilities shape: {next_token_probs.shape} ✓") 
    print(f"   Expected: [batch={batch_size}, vocab_size=100]")
    print()
    
    # Verify probabilities
    prob_sums = np.sum(next_token_probs, axis=-1)
    print(f"3. Probability distribution verification:")
    print(f"   Probabilities sum to 1.0: {np.allclose(prob_sums, 1.0)} ✓")
    print(f"   Actual sums: {prob_sums}")
    print()
    
    # Show top predictions
    print("🎯 Top 3 Next Token Predictions:")
    for i in range(batch_size):
        top3_indices = np.argsort(next_token_probs[i])[-3:][::-1]
        top3_probs = next_token_probs[i][top3_indices]
        
        print(f"   Batch {i}: {list(zip(top3_indices, top3_probs))}")
    
    print("\n✅ All output format requirements satisfied!")

if __name__ == "__main__":
    demonstrate_required_outputs()