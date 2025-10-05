# examples/attention_visualization.py
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.transformer import TransformerDecoder
from src.utils import create_causal_mask, layer_norm

def visualize_attention_weights():
    """Visualize attention patterns in the transformer"""
    print("🎨 Attention Visualization Demo")
    print("=" * 40)
    
    # Create small model for visualization
    model = TransformerDecoder(
        vocab_size=100,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        max_seq_len=20
    )
    
    # Create meaningful test sequence
    input_ids = np.array([[1, 10, 15, 20, 25, 30, 35, 40]])  # Single batch
    seq_len = input_ids.shape[1]
    
    print(f"Input sequence: {input_ids[0]}")
    print(f"Sequence length: {seq_len}")
    
    # Get embeddings and pass through first layer
    x = model.token_embedding.forward(input_ids)
    x = model.positional_encoding.forward(x)
    
    # Get attention weights from first transformer layer
    layer = model.layers[0]
    mask = create_causal_mask(seq_len)
    
    # Pre-norm and attention
    x_norm1 = layer_norm(x, layer.ln1_gamma, layer.ln1_beta)
    attn_output, attn_weights = layer.self_attention.forward(x_norm1, mask)
    
    # attn_weights shape: [batch, n_heads, seq_len, seq_len]
    print(f"Attention weights shape: {attn_weights.shape}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Multi-Head Attention Visualization', fontsize=16)
    
    for head in range(4):  # 4 attention heads
        row, col = head // 2, head % 2
        ax = axes[row, col]
        
        # Get attention matrix for this head
        attn_matrix = attn_weights[0, head]  # [seq_len, seq_len]
        
        # Create heatmap
        im = ax.imshow(attn_matrix, cmap='Blues', aspect='auto')
        ax.set_title(f'Head {head + 1}')
        ax.set_xlabel('Key Position')
        ax.set_ylabel('Query Position')
        
        # Add colorbar
        plt.colorbar(im, ax=ax)
        
        # Add text annotations
        for i in range(seq_len):
            for j in range(seq_len):
                if attn_matrix[i, j] > 0.01:  # Only show significant weights
                    text = ax.text(j, i, f'{attn_matrix[i, j]:.2f}',
                                 ha="center", va="center", color="red", fontsize=8)
    
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=300, bbox_inches='tight')
    print("✅ Attention visualization saved as 'attention_visualization.png'")
    
    # Analyze attention patterns
    print("\n📊 Attention Analysis:")
    for head in range(4):
        attn_matrix = attn_weights[0, head]
        
        # Check if it's following causal pattern
        upper_tri_sum = np.sum(np.triu(attn_matrix, k=1))
        diagonal_attention = np.mean(np.diag(attn_matrix))
        
        print(f"Head {head + 1}:")
        print(f"  - Upper triangular sum: {upper_tri_sum:.6f} (should be ~0)")
        print(f"  - Average self-attention: {diagonal_attention:.3f}")
        print(f"  - Max attention weight: {np.max(attn_matrix):.3f}")
    
    return attn_weights

def plot_attention_patterns_comparison():
    """Compare attention patterns across different layers"""
    print("\n🔍 Comparing Attention Across Layers")
    print("=" * 40)
    
    model = TransformerDecoder(vocab_size=50, d_model=32, n_heads=2, n_layers=3, d_ff=128)
    input_ids = np.array([[1, 5, 10, 15, 20, 25]])
    
    # Collect attention weights from each layer
    x = model.token_embedding.forward(input_ids)
    x = model.positional_encoding.forward(x)
    
    all_attention_weights = []
    
    for layer_idx, layer in enumerate(model.layers):
        seq_len = x.shape[1]
        mask = create_causal_mask(seq_len)
        
        x_norm1 = layer_norm(x, layer.ln1_gamma, layer.ln1_beta)
        attn_output, attn_weights = layer.self_attention.forward(x_norm1, mask)
        all_attention_weights.append(attn_weights)
        
        # Continue through the layer for next iteration
        x = x + attn_output
        x_norm2 = layer_norm(x, layer.ln2_gamma, layer.ln2_beta)
        ffn_output = layer.feed_forward.forward(x_norm2)
        x = x + ffn_output
    
    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Attention Patterns Across Transformer Layers', fontsize=14)
    
    for layer_idx in range(3):
        ax = axes[layer_idx]
        
        # Average across heads for simplicity
        avg_attention = np.mean(all_attention_weights[layer_idx][0], axis=0)
        
        im = ax.imshow(avg_attention, cmap='Reds', aspect='auto')
        ax.set_title(f'Layer {layer_idx + 1}')
        ax.set_xlabel('Key Position')
        if layer_idx == 0:
            ax.set_ylabel('Query Position')
        
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig('layer_attention_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ Layer comparison saved as 'layer_attention_comparison.png'")

if __name__ == "__main__":
    # Install matplotlib if not available
    try:
        import matplotlib.pyplot as plt
        visualize_attention_weights()
        plot_attention_patterns_comparison()
    except ImportError:
        print("❌ matplotlib not available. Install with: pip install matplotlib")
        print("Running without visualization...")
        
        # Still demonstrate attention extraction
        model = TransformerDecoder(vocab_size=50, d_model=32, n_heads=2, n_layers=2, d_ff=128)
        input_ids = np.array([[1, 5, 10, 15]])
        
        x = model.token_embedding.forward(input_ids)
        x = model.positional_encoding.forward(x)
        layer = model.layers[0]
        seq_len = x.shape[1]
        mask = create_causal_mask(seq_len)
        
        from src.utils import layer_norm
        x_norm1 = layer_norm(x, layer.ln1_gamma, layer.ln1_beta)
        attn_output, attn_weights = layer.self_attention.forward(x_norm1, mask)
        
        print("Attention weights (first head):")
        print(attn_weights[0, 0])