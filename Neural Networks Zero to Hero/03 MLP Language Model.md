---
title: "03 MLP Language Model"
date: 2026-12-20
tags: [language-models, embeddings, training]
aliases: [makemore part 2, MLP, embeddings]
video: TCH_1BHY58I
---

# 03 MLP Language Model

> [!abstract] The idea in short
> Give each token a small vector of learned numbers: an **embedding**. Similar tokens move near each other during training. The model can then use what it learned about one token for a similar token. This note also covers the basic skills of training: mini-batches, learning rate search, and data splits.

Video: [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) (1 h 16 min). The model follows the paper by Bengio et al. (2003).

## 1. Why embeddings help

> [!tip] Intuition: the dog in the room
> The model must complete "A dog was running in a ___". It never saw this exact text. But it saw "**The** dog was running in a ___". If the vectors for "a" and "the" are near each other, the model treats the two sentences in almost the same way. Knowledge moves through the embedding space. ([0:04](https://youtu.be/TCH_1BHY58I?t=240))

A count table cannot do this. In a table, each context is separate from all others.

The embeddings start at random positions. Backpropagation moves them, like all other parameters. After training, Karpathy plots the 2D embeddings of the letters ([1:05](https://youtu.be/TCH_1BHY58I?t=3900)):

- The vowels a, e, i, o, u form a group. The network sees them as almost interchangeable.
- The letter q and the token `.` sit far away. They behave in special ways.

## 2. The model

![The MLP language model](figures/03-mlp-architecture.png)

*[Edit the figure](figures/03-mlp-architecture.excalidraw)*

1. Take the last 3 characters. This number is the **block size** (context length).
2. Look up the embedding of each one in the same table `C`.
3. Join the three vectors into one.
4. Apply a hidden layer with tanh.
5. Apply an output layer that gives 27 logits.

```python
emb    = C[X]                               # (32, 3, 2): batch, context, embedding
h      = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
loss   = F.cross_entropy(logits, Y)
```

An embedding table and a linear layer on one-hot inputs are the same thing. The lookup `C[X]` is only faster.

## 3. Two useful PyTorch facts

**`view` is almost free.** A tensor is always one long line of numbers in memory. The shape is only a rule for how to read that line. `view` changes the rule and copies nothing. `torch.cat` makes new memory, so it costs more. ([0:23](https://youtu.be/TCH_1BHY58I?t=1380))

**Use `F.cross_entropy`, not your own version.** ([0:33](https://youtu.be/TCH_1BHY58I?t=1980))

- It is faster, because it does not store the steps in between.
- Its backward pass is simpler, because the math reduces to a short formula.
- It is safe for large numbers. $e^{100}$ is too large for a 32-bit float. You can subtract the same number from all logits and the probabilities do not change. PyTorch subtracts the maximum, so the largest logit becomes 0.

## 4. Mini-batches

The full data set has 228,000 examples. One exact step over all of them is slow. Use 32 random examples for each step.

> [!tip] Intuition: many rough steps beat a few perfect steps
> A small batch gives a noisy gradient. The direction is not exact, but it is good enough. It is much better to take many approximate steps than a few exact ones. ([0:43](https://youtu.be/TCH_1BHY58I?t=2580))

This noise makes the loss curve look thick.

## 5. How to find a learning rate

![Learning rate search](figures/03-lr-finder.png)

*A sketch of the shape of the curve. [Edit the figure](figures/03-lr-finder.excalidraw)*

1. Try some values by hand. Find one that is too slow (0.001) and one that is unstable (1).
2. Make 1,000 values between them. Space the **exponents** evenly: $10^{-3}$ to $10^{0}$.
3. Train for 1,000 steps. Use the next value at each step.
4. Plot the loss against the exponent. Choose a value in the valley, before the loss becomes unstable. Here it is $10^{-1} = 0.1$. ([0:49](https://youtu.be/TCH_1BHY58I?t=2940))

Train for a long time with this value. When the loss stops improving, divide the learning rate by 10 and train a little more. This is **learning rate decay**.

## 6. Three data splits

A large model can memorize its training data. Its training loss is then very low, but it fails on new data. This is **overfitting**. So we split the data:

| Split | Size | Use |
|---|---|---|
| Train | 80% | Fit the **parameters** |
| Dev (validation) | 10% | Choose the **hyperparameters**: layer size, embedding size, learning rate |
| Test | 10% | Measure the final result, very few times |

Each time you look at the test loss and then change something, you train on the test set a little. ([0:55](https://youtu.be/TCH_1BHY58I?t=3300))

## 7. Read the two losses

| You see | It means | What to do |
|---|---|---|
| Train ≈ dev, both high | **Underfitting.** The model is too small. | Make the model larger |
| Train much lower than dev | **Overfitting.** The model memorizes. | More data or more regularization |

**Find the bottleneck.** In the lecture, a hidden layer of 300 neurons instead of 100 helped only a little. The problem was the embedding. Two numbers are not enough to describe 27 characters. With 10 numbers, the loss improved. ([1:04](https://youtu.be/TCH_1BHY58I?t=3840))

| Model | Dev loss |
|---|---|
| Bigram | about 2.45 |
| MLP, 2D embedding | about 2.24 |
| MLP, 10D embedding, 200 neurons | about 2.17 |

> [!tip] First test: overfit a small batch
> Train on only 32 examples. The loss must become very small. If it does not, there is a bug. Here it cannot reach exactly 0, because the input `...` has many correct answers: e, o, a, i and s all start a name. ([0:39](https://youtu.be/TCH_1BHY58I?t=2340))

## Check yourself

> [!question]- Why is the loss that you print in each step noisy?
> It is the loss of one random mini-batch. Measure the loss on a full split to compare models.

> [!question]- Why space the learning rates by exponent?
> Learning rates act on a scale of multiplication. The step from 0.001 to 0.01 matters as much as the step from 0.1 to 1.

---
Related: This note extends [02 Bigram Language Model](02%20Bigram%20Language%20Model.md). [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md) fixes the start of training. [06 WaveNet](06%20WaveNet.md) uses a longer context. [Training Playbook](../Concepts/Training%20Playbook.md)
