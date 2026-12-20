---
title: "AI Atlas MOC"
date: 2026-12-20
tags: [moc, index]
aliases: [Map of Content, Home, Index]
---

# AI Atlas: Map of Content

A vault for notes about AI, LLMs and agents.

## Start here

- [Big Ideas](Concepts/Big%20Ideas.md): the most important intuitions, in five minutes
- [Training Playbook](Concepts/Training%20Playbook.md): a checklist to train and debug a network
- [Glossary](Concepts/Glossary.md): short definitions

## Course: Neural Networks, Zero to Hero

By Andrej Karpathy. Ten lectures, about 19 hours. [Playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)

| Note | Read it to learn |
|---|---|
| [01 Micrograd and Backpropagation](Neural%20Networks%20Zero%20to%20Hero/01%20Micrograd%20and%20Backpropagation.md) | How a network learns |
| [02 Bigram Language Model](Neural%20Networks%20Zero%20to%20Hero/02%20Bigram%20Language%20Model.md) | What a language model is, and what the loss means |
| [03 MLP Language Model](Neural%20Networks%20Zero%20to%20Hero/03%20MLP%20Language%20Model.md) | Embeddings and the basic skills of training |
| [04 Activations, Gradients and BatchNorm](Neural%20Networks%20Zero%20to%20Hero/04%20Activations%2C%20Gradients%20and%20BatchNorm.md) | How to keep a network healthy |
| [05 Backprop by Hand with Tensors](Neural%20Networks%20Zero%20to%20Hero/05%20Backprop%20by%20Hand%20with%20Tensors.md) | What gradients really do |
| [06 WaveNet](Neural%20Networks%20Zero%20to%20Hero/06%20WaveNet.md) | Why to mix information slowly |
| [07 Building GPT](Neural%20Networks%20Zero%20to%20Hero/07%20Building%20GPT.md) | Attention and the transformer |
| [08 State of GPT](Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) | How ChatGPT is trained, and how to prompt it |
| [09 GPT Tokenizer](Neural%20Networks%20Zero%20to%20Hero/09%20GPT%20Tokenizer.md) | Why LLMs fail at spelling and arithmetic |
| [10 Reproducing GPT-2](Neural%20Networks%20Zero%20to%20Hero/10%20Reproducing%20GPT-2.md) | Real training: speed, settings and evaluation |

**Little time?** Read 1, 7 and 8.

## How the notes connect

```mermaid
flowchart LR
  L1[1 Backprop] --> L2[2 Bigram] --> L3[3 MLP] --> L4[4 BatchNorm]
  L1 --> L5[5 Backprop by hand]
  L4 --> L5
  L4 --> L6[6 WaveNet]
  L6 --> L7[7 GPT]
  L4 --> L7
  L7 --> L8[8 State of GPT]
  L7 --> L9[9 Tokenizer]
  L9 --> L10[10 GPT-2]
  L7 --> L10
```

## Other topics

- [Agents](Agents/Agents.md): ideas about LLM agents

## How to add a note

1. Copy [Note Template](Templates/Note%20Template.md).
2. Put the note in the folder of its topic.
3. Add a link to it on this page.
4. End the note with links to related notes.
