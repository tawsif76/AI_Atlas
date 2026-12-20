---
title: "05 Backprop by Hand with Tensors"
date: 2026-12-20
tags: [backpropagation, pytorch, debugging]
aliases: [makemore part 4, backprop ninja, leaky abstraction]
video: q8SA3rM6ckI
---

# 05 Backprop by Hand with Tensors

> [!abstract] The idea in short
> `loss.backward()` is easy to use, but it does not protect you from mistakes. This lecture writes the full backward pass by hand. A few simple rules are enough, even for matrix multiplication. The best result is a clear picture of what the loss does: it **pushes and pulls** on the logits.

Video: [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) (1 h 55 min)

## 1. Why do this by hand?

> [!tip] Backpropagation is a leaky abstraction
> You cannot connect any blocks you like and expect the network to train. Saturated neurons, dead neurons and exploding gradients are all invisible if you treat `backward()` as magic. You must know the internals to find the fault. ([0:01](https://youtu.be/q8SA3rM6ckI?t=60))

**A real example.** Karpathy found public code that tried to limit very large *gradients*. The author limited the *loss* instead. A loss at its limit is constant, so its gradient is 0. The network then ignored exactly the examples that were hardest. ([0:02](https://youtu.be/q8SA3rM6ckI?t=120))

About ten years before this lecture, everyone wrote the backward pass by hand. Nobody does it now, except as an exercise.

## 2. Five rules that cover almost everything

1. **The gradient has the same shape as the value.** If `W` is 64 × 27, then `dW` is 64 × 27.
2. **Local derivative × incoming gradient.** This is the chain rule from lecture 1.
3. **If a value is used many times, add its gradients.**
4. **A sum and a copy are opposites.** See the figure.
5. **For matrix multiplication, let the shapes guide you.**

![A copy and a sum are opposites](figures/05-sum-broadcast-duality.png)

*[Edit the figure](figures/05-sum-broadcast-duality.excalidraw)*

> [!tip] Intuition: sum and copy are opposites
> Forward **copy** (broadcast) → backward **sum**. One value was used in many places, so its gradients add.
> Forward **sum** → backward **copy**. A plus node gives the same gradient to all its inputs. ([1:09](https://youtu.be/q8SA3rM6ckI?t=4140))

## 3. Matrix multiplication without a formula

For $D = A \cdot B + c$:

$$dA = dD \cdot B^T \qquad dB = A^T \cdot dD \qquad dc = \text{sum of } dD \text{ over the rows}$$

Karpathy says that he never remembers these formulas. He uses the shapes. ([0:50](https://youtu.be/q8SA3rM6ckI?t=3000))

Example: `logits = h @ W2 + b2`.

- `dh` must be 32 × 64, the shape of `h`.
- We have `dlogits` (32 × 27) and `W2` (64 × 27).
- Only one product gives 32 × 64: `dlogits @ W2.T`. That is the correct answer.

**How to prove it:** write a 2 × 2 example on paper. Every element is only a few products and sums. You already know how to find those derivatives.

## 4. Other useful steps

| Forward | Backward | Reason |
|---|---|---|
| `log(p)` | `(1/p) * dlogp` | A low probability makes the gradient larger |
| `max` over a row | Send the gradient only to the position of the maximum | The other values had no effect |
| `tanh` | `(1 - h**2) * dh` | Uses the output, so no new work |
| `view` (reshape) | `view` back to the old shape | Only the shape changed |
| Table lookup `C[X]` | Add each gradient to its row of `C` | A row can be used many times |

The gradient of the maximum logit comes out as almost 0. This is correct. We subtract the maximum only for safe numbers, and it does not change the probabilities. ([0:36](https://youtu.be/q8SA3rM6ckI?t=2160))

## 5. Cross-entropy: a long path becomes one line

Step by step, the path from loss to logits needs many operations. With pen and paper, almost everything cancels:

$$\frac{\partial \text{loss}}{\partial \text{logit}_i} = p_i - y_i$$

Here $p$ is the predicted probability. $y$ is 1 for the correct character and 0 for all others.

![Push and pull on the logits](figures/05-push-pull.png)

*The bars show the gradient-descent force on each logit, $y_i - p_i$. The correct answer is c.*

> [!tip] Intuition: the loss is a system of forces
> The loss **pulls up** the correct logit and **pushes down** all others.
>
> - The total push equals the total pull. The gradients in each row sum to 0.
> - The size of the force equals the size of the mistake. A perfect prediction gives no force.
> - A very confident wrong answer gets a very strong push.
>
> Think of the network as a large system of ropes and pulleys. You pull at the logits. The tension moves through the machine to every weight. Each weight gives way a little. That is training. ([1:34](https://youtu.be/q8SA3rM6ckI?t=5640))

## 6. BatchNorm: also one line

You can do the same for batch normalization. Draw the graph first: $x \to \mu \to \sigma^2 \to \hat{x} \to y$. Then go back one node at a time, and sum over all arrows that leave each node.

One nice detail: the gradient from $\sigma^2$ to $\mu$ is exactly 0, because $\mu$ is the mean of the $x$ values. ([1:42](https://youtu.be/q8SA3rM6ckI?t=6120))

> [!warning] Divide by n or by n − 1?
> For a small sample, division by $n$ gives a variance that is too low. Division by $n-1$ corrects this (**Bessel's correction**). The BatchNorm paper uses $n$ in training and $n-1$ at test time. Karpathy thinks this difference is a bug. He prefers $n-1$ in both. ([1:05](https://youtu.be/q8SA3rM6ckI?t=3900))

## 7. How to check your gradients

Compare your result with PyTorch. Check three things: exact equality, approximate equality, and the largest difference. A difference near $10^{-9}$ is only rounding.

**Do not test with zeros.** If the weights start at exactly 0, a wrong gradient can look correct. Use small random numbers. ([0:08](https://youtu.be/q8SA3rM6ckI?t=480))

The final backward pass for the full network has about 20 lines. It gives the same loss as `loss.backward()`.

## Check yourself

> [!question]- A bias of shape (64) is added to a tensor of shape (32, 64). What is its gradient?
> The bias was copied 32 times in the forward pass. So sum the incoming gradient over the 32 rows.

> [!question]- The model gives the correct character a probability of 1. What is the gradient on the logits?
> All zeros. $p - y = 0$ for each character, so nothing changes.

---
Related: This note does the work of [01 Micrograd and Backpropagation](01%20Micrograd%20and%20Backpropagation.md) with tensors. It uses the network from [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md). [Training Playbook](../Concepts/Training%20Playbook.md)
