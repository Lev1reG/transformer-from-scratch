# examples/simple_demo.py
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.transformer import TransformerDecoder

def main():
    print("🤗 Transformer from Scratch Demo")
    print("=" * 40)
    
    # Create model
    model = TransformerDecoder(
        vocab_size=1000,
        d_model=128,
        n_heads=8,
        n_layers=4,
        d_ff=512,
        max_seq_len=50
    )
    
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    # Demo sequence
    input_ids = np.array([[1, 15, 23, 42, 8, 156, 789]])
    print(f"Input: {input_ids[0]}")
    
    # Generate
    generated = model.generate(input_ids, max_new_tokens=5)
    print(f"Generated: {generated[0]}")

if __name__ == "__main__":
    main()