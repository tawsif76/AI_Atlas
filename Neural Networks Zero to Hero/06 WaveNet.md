---
title: "06 WaveNet"
date: 2026-12-20
tags: [language-models, architecture, pytorch]
aliases: [makemore part 5, hierarchical model, progressive fusion]
video: t3YJ5hKiMQ0
---

# 06 WaveNet

> [!abstract] The idea in short
> Do not push all characters into one layer at the same time. Join them in pairs, then join the pairs, and so on. The information mixes slowly, as in a tree. This is the main idea of WaveNet (2016).

Video: [Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) (56 min)

## 1. The problem with the flat model

The MLP takes all characters and squeezes them into one hidden layer in the first step. With more context, this first layer must do too much. A deeper network does not help if the first layer already lost the details. ([0:17](https://youtu.be/t3YJ5hKiMQ0?t=1020))

![Flat fusion and tree fusion](figures/06-flat-vs-tree.png)

*[Edit the figure](figures/06-flat-vs-tree.excalidraw)*

> [!tip] Intuition: mix slowly
> Two characters become one pair. Two pairs become one group of four. Two groups become one group of eight. Each layer has a small and clear job. ([0:18](https://youtu.be/t3YJ5hKiMQ0?t=1080))

## 2. How to build it

For 8 characters with embeddings of 10 numbers:

| Step | Flat model | Tree model |
|---|---|---|
| After embedding | 4 × 8 × 10 | 4 × 8 × 10 |
| After flatten | 4 × **80** | 4 × **4 × 20** |
| Next layers | One large layer | 4 pairs → 2 groups → 1 output |

(The first number, 4, is the batch size.)

Two facts make this easy:

- **Matrix multiplication in PyTorch uses only the last dimension.** All dimensions before it are batch dimensions. So the four pairs run in parallel with the same weights. ([0:24](https://youtu.be/t3YJ5hKiMQ0?t=1440))
- **`view` can join neighbours at no cost.** `x.view(B, T // n, C * n)` puts `n` neighbours side by side.

## 3. A silent bug in BatchNorm

BatchNorm was written for inputs with two dimensions. Now it gets three. The code ran with no error, but it was wrong. ([0:38](https://youtu.be/t3YJ5hKiMQ0?t=2280))

- **Wrong:** it took the mean over the 32 examples only. It kept separate statistics for each of the 4 positions.
- **Correct:** take the mean over the examples **and** the positions. Each channel then uses 32 × 4 numbers, so its estimate is more stable.

The fix is `x.mean((0, 1))` for inputs with three dimensions. The validation loss improved a little, from 2.029 to 2.022.

> [!bug] Broadcasting hides mistakes
> Code that runs is not always correct. Print the shape after every layer. Also check the shapes of internal values, such as the running mean.

> [!bug] Forgot evaluation mode
> Karpathy sampled with BatchNorm still in training mode. The batch had one example. The variance of one number is not defined, so the result was `nan`. Always change to evaluation mode before you test or sample. ([0:15](https://youtu.be/t3YJ5hKiMQ0?t=900))

## 4. Results

| Model | Parameters | Validation loss |
|---|---|---|
| Flat, 3 characters | 12,000 | 2.10 |
| Flat, 8 characters | 22,000 | 2.027 |
| Tree, 8 characters | 22,000 | 2.022 |
| Tree, larger | 76,000 | 1.993 |

Read this table with care. Most of the gain came from **more context** and **more parameters**. At the same size, the tree was only a little better. Karpathy did not tune it. He says it is possible that a tuned flat model is just as good. ([0:55](https://youtu.be/t3YJ5hKiMQ0?t=3300))

## 5. What do convolutions add?

They add speed, not a new model. ([0:46](https://youtu.be/t3YJ5hKiMQ0?t=2760))

The name "DeAndre" gives 8 training examples, one for each position. Our code runs the tree 8 separate times. A **convolution** slides the same tree along the name in one operation. It is faster for two reasons:

1. The loop runs inside the GPU code, not in Python.
2. Neighbour trees share nodes. Each shared node is calculated only once.

## 6. How the work is really done

- Build a layer in a notebook first. Check all shapes. Then copy the code to the repository and start experiments there.
- Expect to spend much time on tensor shapes.
- Do not trust the documentation blindly. Karpathy says that the PyTorch documentation can be wrong or incomplete. ([0:53](https://youtu.be/t3YJ5hKiMQ0?t=3180))
- Smooth a noisy loss curve. Take the mean of each group of 1,000 steps and plot the means.
- Use a real system for experiments. Plot the training loss and the validation loss, and search the hyperparameters. This lecture only guessed, and he says so.

This lecture also rebuilt the main parts of `torch.nn`: `Embedding`, `Flatten`, `Linear` and `Sequential`. From here, we can use the real ones, because we know what they do.

## Check yourself

> [!question]- Why keep the number of parameters equal in the comparison?
> A larger model is often better. With equal size, the difference comes from the architecture.

> [!question]- The tree has 3 layers and each joins 2 items. How many characters does the output see?
> $2^3 = 8$.

---
Related: This note extends [03 MLP Language Model](03%20MLP%20Language%20Model.md) and uses the layers from [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md). [07 Building GPT](07%20Building%20GPT.md) replaces the fixed tree with attention, so each token chooses what to look at.
