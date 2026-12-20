---
title: "Big Ideas"
date: 2026-12-20
tags: [intuition, summary]
aliases: [intuitions, Karpathy intuitions]
---

# Big Ideas

> [!abstract] What this is
> The best intuitions from the ten lectures, in one place. Read this page to review the full series in five minutes.

## The story of the series

![From one character to a full transformer](figures/series-journey.png)

*The model changes in each lecture. The output side stays the same: logits → softmax → loss → gradient. [Edit the figure](figures/series-journey.excalidraw)*

## How networks learn

- **A gradient is a sensitivity.** It says how much the loss changes if you move one number a little. → [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md)
- **Rates multiply.** A car is twice as fast as a bicycle. The bicycle is four times as fast as a man. So the car is eight times as fast as the man. This is the chain rule. → [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md)
- **Plus copies the gradient. Times exchanges the inputs.** → [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md)
- **Copy and sum are opposites.** One in the forward pass becomes the other in the backward pass. → [5](../Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md)
- **The loss is a force.** It pulls the correct answer up and pushes the wrong answers down. The force equals the mistake. → [5](../Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md)
- **Many rough steps beat a few exact steps.** → [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md)
- **Regularization is a spring** that pulls weights to zero. → [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md)

## How to keep a network healthy

- **Backpropagation is a leaky abstraction.** You must know what is inside. → [5](../Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md)
- **Do not be confidently wrong at the start.** → [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md)
- **A flat region has no gradient.** A neuron that stays there is dead. → [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md)
- **If you want standard values, make them standard.** This is normalization. → [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md)
- **Residual connections are a highway for gradients.** → [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md)

## How language models work

- **One text contains many examples.** Each position is a prediction task. → [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md)
- **Logits are log counts.** Softmax turns them into probabilities. → [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md)
- **Embeddings move knowledge** between similar words. → [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md)
- **Mix information slowly.** → [6](../Neural%20Networks%20Zero%20to%20Hero/06%20WaveNet.md)
- **Attention is communication. The MLP is thinking.** → [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md)
- **Query: what I look for. Key: what I contain. Value: what I tell you.** → [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md)
- **The model sees tokens, not letters.** → [9](../Neural%20Networks%20Zero%20to%20Hero/09%20GPT%20Tokenizer.md)

## How to work with LLMs

- **An LLM imitates. It does not try to succeed.** Ask for quality. → [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md)
- **It needs tokens to think.** → [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md)
- **To judge is easier than to create.** This is one possible reason why RLHF works. → [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md)
- **The context window is its working memory.** Put the facts there. → [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md)

## How computers make it fast

- **Everything except the math idea is efficiency.** → [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md)
- **Memory movement is the cost, not calculation.** → [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md)

---
Related: [Glossary](Glossary.md), [Training Playbook](Training%20Playbook.md)
