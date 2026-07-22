# Character-Level RNN Text Generator

A vanilla recurrent neural network, implemented **from scratch in NumPy**, that learns to generate English text one character at a time. Trained on the text of *Harry Potter and the Goblet of Fire*, it produces novel passages in the style of the book. Built for a course in Deep Learning.

Everything from the forward pass, backpropagation through time, the optimizer, to the text synthesis is written by hand. PyTorch is used only to verify that the analytical gradients are correct.

## Sample output

A 1000-character passage synthesized by the trained model (seeded from `.`):

> "And Dumbledore quiet.  Hat body," said do," sail of gazend in you jubblust toment ween the cander and me flot a man flapped. [...] "The crow well gand.  There Harry!"  she and she wands.

The model has clearly learned word shapes, spacing, capitalization, quotation marks, and dialogue punctuation from raw characters alone.

## Features

- **RNN implemented from scratch** — hidden-state recurrence, `tanh` activation, and softmax output, with no deep-learning framework in the training loop.
- **Backpropagation through time (BPTT)** — full manual gradient derivation for `U`, `W`, `V`, `b`, and `c`.
- **Adam optimizer** — hand-implemented with bias correction.
- **Gradient checking** — analytical gradients are compared against PyTorch autograd via relative error, confirming correctness before training.
- **Text synthesis** — samples characters autoregressively from the model's output distribution.
- **Training diagnostics** — smooth (exponentially weighted) loss tracking, periodic text samples every 10,000 steps, best-model checkpointing, and a loss curve plot.

## Bonus features (`Assignment4 Bonus.py`)

- **Mini-batch training** — vectorized training over batches of sequences, with a comparison of batch size 1 vs 10 on convergence.
- **Temperature sampling** — scale the output distribution to trade off between conservative and creative generation.
- **Nucleus (top-p) sampling** — restrict sampling to the smallest set of characters whose cumulative probability exceeds a threshold.
- **Gradient-computation timing** — benchmark of row-wise vs column-wise gradient formulations.

## Results

Trained for ~100,000 update steps (sequence length 25, hidden size 100) with Adam. The smooth loss falls from about **4.35** at initialization to a best of roughly **1.53**. Generated samples become progressively more word-like over training — from random characters at step 0 to coherent pseudo-English by step 100,000.

![Smooth loss during training](smooth_loss.png)

## Project structure

| File | Role |
|------|------|
| `Assignment4.py` | Main RNN — data loading, forward/backward pass, Adam, training loop, synthesis |
| `Assignment4 Bonus.py` | Extended version: mini-batching, temperature and nucleus sampling, timing |
| `torch_gradient_computations_column_wise.py` | PyTorch reference gradients (column-wise) for gradient checking |
| `torch_gradient_computations_row_wise.py` | PyTorch reference gradients (row-wise) |
| `goblet_book.txt` | Training corpus (*Harry Potter and the Goblet of Fire*) |
| `training_log.pkl` | Saved run: smooth-loss history, periodic samples, and best model weights |
| `best_passage.txt` | 1000-character passage from the best model |
| `samplesTempNucleus.txt` | Samples generated at different temperatures and nucleus thresholds |
| `smooth_loss.png` | Training loss curve |
| `smooth_loss_batch_comparison.png` | Loss comparison for different batch sizes (bonus) |

## Requirements

- Python 3
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/) — loss plots
- [PyTorch](https://pytorch.org/) — only for gradient checking, not for training

```bash
pip install numpy matplotlib torch
```

## Usage

Make sure `goblet_book.txt` is in the working directory, then train and generate:

```bash
python Assignment4.py
```

This trains the RNN, saves the run to `training_log.pkl`, writes the loss curve to `smooth_loss.png`, and prints a 1000-character sample from the best model.

To run the bonus version (mini-batching and temperature/nucleus sampling):

```bash
python "Assignment4 Bonus.py"
```

The `debug*` functions inside each file (e.g. `debugGrads`, `debugForwardPass`) can be called to reproduce the gradient checks and sanity tests.

## How it works

At each step the network reads a one-hot character, updates its hidden state

```
a_t = W·h_{t-1} + U·x_t + b
h_t = tanh(a_t)
o_t = V·h_t + c
p_t = softmax(o_t)
```

and predicts a probability distribution over the next character. Training minimizes the average cross-entropy between the predicted and actual next characters over each length-25 sequence, carrying the hidden state across sequences within an epoch. Generation runs the same recurrence but feeds each sampled character back in as the next input.