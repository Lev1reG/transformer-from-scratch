# Transformer from Scratch with NumPy

A decoder-only Transformer implementation (GPT-style) built from scratch using only NumPy.

## Architecture Overview

The implementation follows a decoder-only architecture (similar to GPT) with the following components:

1. Token Embedding (`embeddings.py`): Converts token IDs to dense vectors
2. Positional Encoding (`embeddings.py`): Sinusoidal position information
3. Multi-Head Attention (`attention.py`): Scaled dot-product attention with causal masking
4. Feed-Forward Network (`layers.py`): Position-wise MLP with GELU activation
5. Layer Normalization (`utils.py`): Pre-norm architecture with residual connections
6. Causal Masking (`utils.py`): Prevents attention to future tokens
7. Output Layer (`layers.py`): Projects to vocabulary space
8. Transformer Layer (`layers.py`): Complete transformer block

## Code Structure

```
transformer-from-scratch/
├── src/
│   ├── __init__.py
│   ├── utils.py              # Utility functions (softmax, layer_norm, masking)
│   ├── embeddings.py         # Token & positional embeddings
│   ├── attention.py          # Multi-head attention mechanism
│   ├── layers.py             # Feed-forward & transformer layers
│   └── transformer.py       # Main Transformer class
├── tests/
│   ├── __init__.py
│   ├── test_comprehensive.py # Complete test suite
│   └── test_output_format.py # Output format verification
├── examples/
│   ├── __init__.py
│   ├── simple_demo.py        # Basic usage demonstration
│   ├── output_verification.py # Output format verification
│   └── attention_visualization.py # Attention pattern visualization
└── README.md
```

### Key Implementation Details

#### Multi-Head Attention (`attention.py`)

```python
# Scaled dot-product attention
scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(d_k))
if mask is not None:
    scores = scores + (mask * -1e9)  # Causal masking
attention_weights = softmax(scores, axis=-1)
output = np.matmul(attention_weights, V)
```

#### Positional Encoding (`embeddings.py`)

```python
# Sinusoidal positional encoding
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

#### Causal Masking (`utils.py`)

```python
# Upper triangular mask
mask = np.triu(np.ones((seq_len, seq_len)), k=1)
# Applied as large negative values before softmax
```

## How to Run

### Prerequisites

```bash
pip install numpy matplotlib # matplotlib only for visualizations
```

### Basic Usage

1. Clone the repository:

```bash
git clone https://github.com/Lev1reG/transformer-from-scratch
cd transformer-from-scratch
```

2. Run the comprehensive test suite:

```bash
python -m tests.test_comprehensive
```

Expected output:

```
==================================================
TESTING TRANSFORMER DECODER
==================================================
Model created successfully!
TransformerDecoder(
    vocab_size=1000,
    d_model=256,
    n_heads=8,
    n_layers=4,
    d_ff=1024,
    max_seq_len=128,
    activation='gelu',
    tie_weights=False,
    total_parameters=3,668,456
)

Input shape: (2, 10)
Sample input: [691 690 273 687 653 973 822 964 679 638]

Logits shape: (2, 10, 1000)
Next token probabilities shape: (2, 1000)
Probabilities sum to 1: True

Testing text generation...
Original sequence: [691 690 273 687 653 973 822 964 679 638]
Generated sequence: [691 690 273 687 653 973 822 964 679 638 162 897 940  68 462]
New tokens: [162 897 940  68 462]

==================================================
TESTING CAUSAL MASKING
==================================================
Attention weights shape: (1, 4, 5, 5)
Attention matrix (first head, first batch):
[[1.         0.         0.         0.         0.        ]
 [0.46834899 0.53165101 0.         0.         0.        ]
 [0.31439545 0.35210889 0.33349566 0.         0.        ]
 [0.18550324 0.29280215 0.30639965 0.21529496 0.        ]
 [0.1672478  0.24288682 0.25948397 0.20427552 0.1261059 ]]

Upper triangular sum (should be ~0): 0.00000000
Causal masking working: True
==================================================
TESTING SHAPES AND DIMENSIONS
==================================================
Input: (1, 1) -> Logits: (1, 1, 50), Probs: (1, 50)
Input: (1, 5) -> Logits: (1, 5, 50), Probs: (1, 50)
Input: (2, 10) -> Logits: (2, 10, 50), Probs: (2, 50)
Input: (3, 20) -> Logits: (3, 20, 50), Probs: (3, 50)
All shape tests passed! ✓
==================================================
ALL TESTS PASSED! 🎉
==================================================
```

3. Run simple demo:

```bash
python -m examples.simple_demo
```

Expected output:

```
🤗 Transformer from Scratch Demo
========================================
Model parameters: 1,048,296
Input: [  1  15  23  42   8 156 789]
Generated: [  1  15  23  42   8 156 789 494 700 114 795 377]
```

4. Verify output format:

```bash
python -m examples.output_verification
```

## Attention Visualization

The attention visualization tool provides insights into how the model processes sequences and maintains causal dependencies.

Run the visualization script:

```bash
python examples/attention_visualization.py
```

This generates two visualizations:

- **attention_visualization.png**: Multi-head attention patterns for a single layer
- **layer_attention_comparison.png**: : Attention evolution across transformer layers

### Multi-Head Attention Visualization

![Multi-Head Attention Visualization](attention_visualization.png)

What you're seeing:

- **4 attention heads** showing different attention patterns
- **Headmap colors**: Blue intensity indicates attention strength (0.0 to 1.0)
- **Causal structure**: Upper triangular region is zero (no future attention)
- **Position relationships**: Each row shows what positions a token attends to

### Layer-wise Attention Comparison

![Layer-wise Attention Comparison](layer_attention_comparison.png)

What you're seeing:

- **Attention evolution** across transformer layers (Layer 1 → 2 → 3)
- **Pattern changes**: How attention focuses differently at each layer
- **Hierarchical processing**: Earlier layers focus on local patterns, later layers on global context
