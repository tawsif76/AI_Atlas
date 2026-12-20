---
title: "07 Building GPT"
date: 2026-12-20
tags: [transformer, attention, language-models, architecture]
aliases: [self-attention, transformer, nanoGPT, attention]
video: kCc8FmEb1nY
---

# 07 Building GPT

> [!abstract] The idea in short
> A transformer does two things again and again. First, tokens **talk** to each other (attention). Then each token **thinks** alone about what it heard (a small MLP). Put many of these blocks in a stack and you have GPT.

Video: [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) (1 h 56 min). The architecture comes from the paper "Attention Is All You Need" (2017).

## 1. The task

The data is Tiny Shakespeare: about 1 million characters, with 65 different characters. The model reads some characters and predicts the next one.

**One chunk contains many examples.** A chunk of 9 characters gives 8 examples, with contexts of length 1 to 8. This is efficient. It also teaches the model to work with any context length, from 1 up to the **block size** (the maximum context). ([0:17](https://youtu.be/kCc8FmEb1nY?t=1020))

**Three dimensions** appear in all of the code:

| Letter | Name | Meaning |
|---|---|---|
| B | Batch | Independent chunks. They never talk to each other. |
| T | Time | Positions in a chunk |
| C | Channels | The numbers that describe one token |

## 2. First idea: take the average of the past

A bigram model sees only the last token. We want tokens to use their history. The simplest method is to take the mean of all earlier tokens and the current one.

A token must never see the **future**, because the future is the answer.

**The matrix trick.** One matrix multiplication can do this for all positions ([0:50](https://youtu.be/kCc8FmEb1nY?t=3000)):

$$
\begin{bmatrix} 1 & 0 & 0 \\ 0.5 & 0.5 & 0 \\ 0.33 & 0.33 & 0.33 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}
=
\begin{bmatrix} x_1 \\ \text{mean of } x_1, x_2 \\ \text{mean of } x_1, x_2, x_3 \end{bmatrix}
$$

Each row says how much to take from each token. You can make the same matrix in three steps:

1. Start with scores of 0.
2. Set the score of each future token to −∞.
3. Apply softmax to each row. A score of −∞ becomes a weight of 0.

This version is important. The scores do not have to be 0. **They can depend on the data.** That is self-attention.

## 3. Self-attention

Not every past token is equally useful. A vowel may look for the consonants before it. Each token makes three vectors:

| Vector | It says |
|---|---|
| **Query** | "This is what I look for." |
| **Key** | "This is what I contain." |
| **Value** | "This is what I tell you, if you find me interesting." |

![Self-attention for one token](figures/07-attention.png)

*[Edit the figure](figures/07-attention.excalidraw)*

1. The query of a token meets the key of each earlier token in a dot product. A good match gives a high score.
2. The mask blocks future tokens.
3. Softmax turns the scores into weights that sum to 1.
4. The output is the weighted sum of the **values**.

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

```python
k, q, v = key(x), query(x), value(x)               # (B, T, head_size)
wei = q @ k.transpose(-2, -1) * head_size**-0.5    # (B, T, T) scores
wei = wei.masked_fill(tril[:T, :T] == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)
out = wei @ v
```

![Attention weights before and after](figures/07-attention-weights.png)

*Left: the simple mean. Right: example weights that depend on the data. Each row is one token. Each row sums to 1.*

> [!tip] Intuition: private and public information
> The vector $x$ is private to the token. The value $v$ is what the token chooses to share with this one head. ([1:10](https://youtu.be/kCc8FmEb1nY?t=4200))

### Facts about attention

- **It is communication on a graph.** Each token is a node. It collects information from the nodes that point to it. In a language model, the first token sees only itself. The eighth token sees all eight. ([1:11](https://youtu.be/kCc8FmEb1nY?t=4260))
- **It has no sense of position.** Attention sees a set of vectors, not a sequence. So we add a **position embedding** to each token embedding.
- **The mask makes it a decoder.** Remove the mask and every token sees all others. That is an **encoder** block. It is useful for tasks such as sentiment analysis.
- **Self or cross?** In self-attention, queries, keys and values all come from the same text. In **cross-attention**, the keys and values come from another source. Example: the French sentence in a translation system.

> [!tip] Why divide by $\sqrt{d_k}$?
> Large vectors give large dot products. Large scores make softmax very sharp: one token gets almost all of the weight. At the start of training, each token should listen to many others. The division keeps the spread of the scores near 1. ([1:17](https://youtu.be/kCc8FmEb1nY?t=4620))

![Softmax becomes sharper when the scores grow](figures/07-softmax-sharpness.png)

*The same four scores, multiplied by 1 and by 8.*

## 4. Multi-head attention

Use several small attention heads in parallel and join their outputs. With 32 channels, use 4 heads of 8 channels.

> [!tip] Intuition: many conversations
> Tokens have much to talk about. One head can look for vowels. Another can look at a certain position. Separate channels keep the topics apart. ([1:23](https://youtu.be/kCc8FmEb1nY?t=4980))

## 5. The transformer block

![The transformer block](figures/07-transformer-block.png)

*[Edit the figure](figures/07-transformer-block.excalidraw)*

```python
x = x + self.sa(self.ln1(x))      # communicate
x = x + self.ffwd(self.ln2(x))    # compute
```

**Feed-forward layer.** After tokens exchange information, each one needs time to think about it. This small MLP works on each token alone. Its inner layer is 4 times wider. ([1:25](https://youtu.be/kCc8FmEb1nY?t=5100))

**Residual connections.** Each part *adds* its result to the main path.

> [!tip] Intuition: the gradient highway
> A plus node copies the gradient to both inputs. So the gradient moves from the loss to the input with nothing in its way. At the start, the side blocks add very little. During training, they slowly become active. This makes deep networks possible to train. ([1:29](https://youtu.be/kCc8FmEb1nY?t=5340))

**LayerNorm.** It is like BatchNorm, but it normalizes each token over its own channels. It does not use other examples. So it needs no running statistics and works the same way in training and at test time. Modern models put it *before* each part (**pre-norm**). The original paper put it after. ([1:34](https://youtu.be/kCc8FmEb1nY?t=5640))

**Dropout.** In each step, set a random part of the values to 0. This trains many smaller networks at the same time. At test time, all of them work together. It reduces overfitting.

## 6. Each idea improves the loss

![Validation loss after each step](figures/07-loss-steps.png)

| Added idea | Validation loss |
|---|---|
| Bigram | 2.5 |
| One attention head | 2.4 |
| Four heads | 2.28 |
| Feed-forward layer | 2.24 |
| Residual connections and a wider feed-forward layer | 2.08 |
| LayerNorm | 2.06 |
| Scale: 6 layers, 384 channels, context of 256, dropout | **1.48** |

The last step changed only the size, plus dropout. It took about 15 minutes on one A100 GPU. The output looks like Shakespeare, but it has no meaning.

## 7. From this model to ChatGPT

GPT-3 has almost the same architecture. It is only much larger.

| | This lecture | GPT-3 |
|---|---|---|
| Parameters | 10 million | 175 billion |
| Training tokens | about 300,000 (counted in OpenAI tokens) | 300 billion |

This is only the first stage, **pretraining**. The result completes documents. If you ask it a question, it can answer with more questions. A second stage, **fine-tuning**, turns it into an assistant. See [08 State of GPT](08%20State%20of%20GPT.md).

## Check yourself

> [!question]- What happens if you remove the mask in a language model?
> Each token can see the answer. The training loss becomes very low, but the model cannot generate text.

> [!question]- Attention and the feed-forward layer do different jobs. Which ones?
> Attention moves information between tokens. The feed-forward layer processes information inside one token.

> [!question]- Why does attention need position embeddings, but a convolution does not?
> A convolution has a fixed layout in space. Attention treats its input as a set, so you must add the position yourself.

---
Related: This note uses normalization from [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md) and replaces the fixed tree of [06 WaveNet](06%20WaveNet.md). [09 GPT Tokenizer](09%20GPT%20Tokenizer.md) replaces characters with better tokens. [10 Reproducing GPT-2](10%20Reproducing%20GPT-2.md) builds the full-size model.
