---
title: "Glossary"
date: 2026-12-20
tags: [glossary, reference]
aliases: [terms, definitions]
---

# Glossary

Short definitions. Each one links to the note that explains the term.

| Term | Meaning | Note |
|---|---|---|
| **Activation function** | A curve, such as tanh or ReLU, that lets a network learn functions that are not linear | [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md) |
| **AdamW** | An optimizer that adjusts the step for each parameter | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Attention** | Tokens collect information from other tokens, with weights that depend on the data | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **Backpropagation** | The chain rule, applied from the loss back to every weight | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **Base model** | A model after pretraining. It completes documents. | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **Batch** | The examples that the model processes in one step | [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) |
| **BatchNorm** | Makes each neuron standard over the batch | [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md) |
| **Bigram** | Two characters or tokens in sequence | [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) |
| **BPE** | Byte pair encoding. It joins the most common pair again and again. | [9](../Neural%20Networks%20Zero%20to%20Hero/09%20GPT%20Tokenizer.md) |
| **Broadcasting** | PyTorch copies a smaller tensor to match a larger one | [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) |
| **Context length** | The maximum number of tokens that the model can see. Also called block size. | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **Cross-entropy** | The usual loss for classification: −log of the probability of the correct answer | [5](../Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md) |
| **DDP** | Distributed data parallel. Many GPUs train one model together. | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Dead neuron** | A neuron that never gets a gradient | [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md) |
| **Dropout** | Sets random values to 0 in training to reduce overfitting | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **Embedding** | A learned vector that represents a token | [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) |
| **Epoch** | One full pass over the training data | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Fan-in** | The number of inputs to a neuron | [4](../Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md) |
| **Fine-tuning** | More training on special data after pretraining | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **Flash attention** | A fast way to calculate attention with little memory traffic | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Gradient** | The derivative of the loss for each parameter | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **Gradient accumulation** | Adds gradients of small batches to simulate a large batch | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Hyperparameter** | A setting that you choose, such as the layer size | [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) |
| **LayerNorm** | Makes each token standard over its own channels | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **Learning rate** | The size of each training step | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **Logits** | Raw output scores, read as log counts | [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) |
| **Loss** | One number that says how bad the predictions are | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **MLP** | Multi-layer perceptron: layers of neurons in sequence | [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) |
| **Overfitting** | The model memorizes the training data and fails on new data | [3](../Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) |
| **Pretraining** | The first and largest stage: predict the next token on internet text | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **RAG** | Finds relevant text and puts it in the prompt | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **Residual connection** | Adds the output of a block to its input | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **RLHF** | Training with a reward model that learned from human rankings | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **SFT** | Supervised fine-tuning on ideal answers | [8](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) |
| **Softmax** | Turns logits into probabilities | [2](../Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) |
| **Special token** | A token that marks structure, such as the end of a document | [9](../Neural%20Networks%20Zero%20to%20Hero/09%20GPT%20Tokenizer.md) |
| **Tensor** | An array of numbers with any number of dimensions | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **Token** | A piece of text, stored as a number | [9](../Neural%20Networks%20Zero%20to%20Hero/09%20GPT%20Tokenizer.md) |
| **Topological sort** | An order in which every node comes after the nodes it needs | [1](../Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) |
| **Transformer** | A stack of blocks with attention and an MLP | [7](../Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) |
| **Weight decay** | Pulls weights to 0 as a form of regularization | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |
| **Weight tying** | The input embedding and the output layer share one matrix | [10](../Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) |

---
Related: [Big Ideas](Big%20Ideas.md), [Training Playbook](Training%20Playbook.md)
