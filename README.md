# PyTorch Function Approximation

A small machine learning project made while learning PyTorch.

The goal of this project is to train a neural network to approximate mathematical
functions and experiment with different neural network configurations.

## Functions

The project started with simple functions and gradually moved to more complex ones.

### Linear

```python
y = 5x + 3
```

### Quadratic

```python
y = x ** 2
```

### Cubic

```python
y = 3 * x ** 3 - 2 * x ** 2 + 5
```
The main experiment uses the cubic function.

### Model

The neural network used for the main experiment has the following architecture:

```txt
Input: 1
  ↓
Linear(1, 64)
  ↓
Activation
  ↓
Linear(64, 64)
  ↓
Activation
  ↓
Linear(64, 64)
  ↓
Activation
  ↓
Linear(64, 1)
  ↓
Output
```

2 activation functions were tested:

- ReLU
- Tanh

### Data

The training data consists of values from `1` to `249` with increments of `0.05`.

### Training

The model is trained using:

- **Optimizer:** Adam
- **Learning rate:** `0.001`
- **Loss function:** Mean Squared Error (MSE)
- **Epochs:** 25,000

# What I learned

This project was mainly created to learn and experiment with:
- PyTorch tensors
- `nn.Linear`
- Activation functions
- ReLU vs Tanh
- Neural network architecture
- Forward propagation
- Backpropagation
- MSE loss
- Adam optimization
- Data normalization
- Extrapolation
- Training vs testing performance
- Random initialization and reproducibility

# Purpose

This is an educational project created while learning PyTorch.