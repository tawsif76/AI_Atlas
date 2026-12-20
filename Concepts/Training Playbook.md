---
title: "Training Playbook"
date: 2026-12-20
tags: [training, debugging, checklist]
aliases: [training checklist, debugging neural networks]
---

# Training Playbook

> [!abstract] What this is
> A checklist for the training of a neural network. It collects the practical advice from all ten lectures in one place. Follow the steps in order.

## 1. Before training

- [ ] **Calculate the expected first loss.** For $C$ classes it is $\ln(C)$. If the real loss is much higher, the model is confidently wrong. → [Lecture 4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md)
- [ ] **Overfit one small batch.** The loss must go almost to 0. If not, there is a bug. → [Lecture 3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md)
- [ ] **Compare with a simple baseline**, such as random guesses or a bigram model. → [Lecture 2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md)
- [ ] **Split the data:** train, validation and test. Use the test set very rarely.
- [ ] **Print the shape after each layer.** → [Lecture 6](../Neural%20Networks%20Zero%20to%20Hero/06%20WaveNet.md)
- [ ] If you copy a known model, **load its weights first** and check the output. → [Lecture 10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md)

## 2. The training step

```python
optimizer.zero_grad()                                     # 1. reset the gradients
for micro_step in range(accum):
    x, y = next_batch()
    logits, loss = model(x, y)
    (loss / accum).backward()                             # 2. add the scaled gradients
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 3. clip
set_lr(optimizer, get_lr(step))                           # 4. warm-up, then decay
optimizer.step()                                          # 5. update
```

## 3. What to watch

| Signal | Healthy | If not |
|---|---|---|
| Training loss and validation loss | Both go down together | Validation loss goes up: overfitting. Both stay high: model too small. |
| Update ÷ data | About $10^{-3}$ | Higher: reduce the learning rate. Lower: increase it. |
| Gradient norm | High at first, then stable | Sudden jumps: bad batch or unstable training |
| Tanh outputs | Few values at ±1 | Reduce the initial weights or add normalization |
| Loss at the start | No steep "hockey stick" | Make the last layer smaller at the start |

## 4. Silent bugs

These bugs give **no error message**. The network still trains, but badly.

| Bug | Fix | Lecture |
|---|---|---|
| You forgot to reset the gradients | `zero_grad()` before each step | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| Gradients replace each other | Use `+=` when a value is used many times | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| Wrong broadcast direction | Use `keepdim=True` and check the sums | [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) |
| You limit the loss, not the gradient | Clip the gradient norm | [5](../Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md) |
| Wrong mode for BatchNorm or dropout | `model.eval()` to test, `model.train()` to train | [6](../Neural%20Networks%20Zero%20to%20Hero/06%20WaveNet.md) |
| BatchNorm uses the wrong dimensions | Reduce over all batch dimensions | [6](../Neural%20Networks%20Zero%20to%20Hero/06%20WaveNet.md) |
| You did not scale the loss in accumulation | Divide by the number of small batches | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| A tensor is not on the GPU | `x = x.to(device)`. It returns a new tensor. | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |

## 5. How to improve a result

1. **Find the bottleneck first.** Is it the model size, the context length, the data or the optimization?
2. Underfitting: make the model larger or train longer.
3. Overfitting: add data, dropout or weight decay.
4. Change one thing at a time. Write down each result.
5. Compare models of equal size when you test a new architecture.

## 6. How to make it faster

1. Use lower precision: TF32 and bfloat16.
2. Use `torch.compile` and flash attention.
3. Use sizes that you can divide by 2 many times.
4. Use the largest batch that fits in memory.
5. Add GPUs with DDP.

Measure in **tokens per second**.

---
Related: [Glossary](Glossary.md), [Big Ideas](Big%20Ideas.md), [04 Activations, Gradients and BatchNorm](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md), [10 Reproducing GPT-2](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md)
