# MNIST Neural Network from Scratch

A 3-layer fully-connected neural network trained on the MNIST handwritten digit dataset, implemented from scratch using only NumPy.

## Architecture

```
784 (input) → 128 (hidden) → 64 (hidden) → 10 (output)
```

- **Activation**: ReLU for hidden layers, Softmax for output layer
- **Loss**: Cross-entropy
- **Initialization**: He initialization
- **Optimizer**: Vanilla SGD

## Results

After 40 epochs with a batch size of 64 and learning rate of 0.001:

| Metric     | Value  |
|------------|--------|
| Train Loss | 0.2450 |
| Train Acc  | 93.06% |
| Test Loss  | 0.2396 |
| Test Acc   | 93.20% |

## Setup

```bash
# Requires Python 3.13+
uv sync
```

## Usage

Open and run `main.ipynb` in Jupyter:

```bash
uv run jupyter notebook main.ipynb
```

## Implementation Details

- **Forward pass**: Matrix multiplication through three layers with ReLU and softmax activations
- **Backpropagation**: Manual gradient computation for all weights and biases
- **Training loop**: Mini-batch gradient descent with shuffled data each epoch
- **Preprocessing**: Pixel values normalized to [0, 1] by dividing by 255

## Dependencies

- NumPy
- Keras (MNIST dataset loader only)
