---
title: "10 Reproducing GPT-2"
date: 2026-12-20
tags: [transformer, training, gpu-performance, evaluation, distributed-training]
aliases: [GPT-2, build-nanogpt, GPU optimization, gradient accumulation, DDP]
video: l8pRSuU81PU
---

# 10 Reproducing GPT-2

> [!abstract] The idea in short
> Build GPT-2 (124 million parameters) from an empty file and train it until it beats the original. The model is the easy part. Most of the work is to make the GPU fast, choose good training settings, and measure the result in an honest way.

Video: [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (4 h 1 min)

OpenAI released GPT-2 in 2019. At the time of the video (2024), you could reproduce this size in about one hour for about 10 dollars.

**Two papers, two halves.** GPT-2 has public weights but few training details. GPT-3 has many details but no public weights. The two models are very similar, so the video uses both.

# Part 1: The model

## Differences from the first transformer

- It is a **decoder only**. There is no encoder and no cross-attention.
- LayerNorm moves **before** attention and before the MLP. One more LayerNorm comes at the end.
- The position embeddings are learned. After training, they look like waves, similar to the fixed ones in the original paper.
- The activation is **GELU**, a smooth form of ReLU. It is never exactly flat, so neurons do not die.

> [!tip] Intuition: a clean main road
> The residual path must have no normalization on it. Then the gradient moves from the loss to the input without change. Each block takes a copy, does its work and adds the result. ([0:18](https://youtu.be/l8pRSuU81PU?t=1080))

> [!tip] Intuition: attention is *reduce*, the MLP is *map*
> Attention collects information from many tokens. The MLP then works on each token alone. A transformer is a repeated map-reduce. ([0:20](https://youtu.be/l8pRSuU81PU?t=1200))

**First step: load the real weights.** Karpathy first loads OpenAI's weights into his own code. If the model writes good text, the code is correct. Only then does he train from zero.

## Weight tying

The first layer (token → vector) and the last layer (vector → token scores) use **the same matrix**.

The reason: two similar tokens should have similar vectors at the input. They should also get similar probabilities at the output. One matrix can do both jobs. This saves about 40 million parameters, which is 30% of the model. ([1:08](https://youtu.be/l8pRSuU81PU?t=4080))

## Initialization

- Weights: standard deviation 0.02. Biases: 0.
- **Residual layers:** multiply by $1/\sqrt{N}$, where $N$ is the number of layers that add to the main path (two per block).

![Growth of the residual stream](figures/10-residual-growth.png)

*Each block adds to the stream, so the spread grows. The factor $1/\sqrt{N}$ keeps it at 1.* ([1:17](https://youtu.be/l8pRSuU81PU?t=4620))

## Two checks before real training

1. The first loss must be near $\ln(50257) \approx 10.8$. He gets about 11.
2. The model must be able to **overfit one batch**. The loss goes almost to 0. ([1:00](https://youtu.be/l8pRSuU81PU?t=3600))

# Part 2: Make it fast

> [!tip] The key fact about GPUs
> The GPU can calculate much faster than it can read its memory. Often the fast cores have nothing to do, because they wait for data. Even 60% use is very good. **So reduce data movement first, not calculations.** ([1:26](https://youtu.be/l8pRSuU81PU?t=5160))

![Memory near the chip is fast but small](figures/10-gpu-memory.png)

*[Edit the figure](figures/10-gpu-memory.excalidraw)*

![Each change makes training faster](figures/10-speedups.png)

| Change | Time per step | What it does |
|---|---|---|
| Start (32-bit floats) | 1,000 ms | |
| TF32 matrix math | 333 ms | Fewer bits inside the multiplication. One line of code. |
| bfloat16 (`autocast`) | 300 ms | Fewer bits in memory too. Use it for the forward pass and the loss. |
| `torch.compile` | 130 ms | Reads all of the code first, then joins operations |
| Flash attention | 96 ms | A new order of work for attention |
| Vocabulary 50257 → 50304 | 93 ms | A "nice" number |
| Fused AdamW | 90 ms | One GPU operation updates all parameters |

This is about **11 times faster** on one A100 GPU, with the same model.

**Why bfloat16 and not float16?** A float has bits for range and bits for precision. bfloat16 keeps the full range and removes precision. float16 also removes range, so it needs an extra tool (a gradient scaler).

**Why `torch.compile` helps.** Normal Python runs one operation at a time. Each one reads from memory and writes back. The compiler sees all operations, keeps the data on the chip and does them together. This is **kernel fusion**. ([1:54](https://youtu.be/l8pRSuU81PU?t=6840))

**Why flash attention helps.** It does *more* calculations but is faster. It never writes the large T × T attention matrix to memory. The number of calculations is not what matters. Memory access is. ([2:01](https://youtu.be/l8pRSuU81PU?t=7260))

**Why nice numbers help.** GPU code works in blocks of 16, 32 or 64. Choose sizes that you can divide by 2 many times. With 50,304 the model does more work but runs faster. The extra tokens are never used, so nothing breaks. ([2:06](https://youtu.be/l8pRSuU81PU?t=7560))

> [!bug] How to measure GPU time
> The CPU only sends work to the GPU and continues. Call `torch.cuda.synchronize()` before you read the clock. Report **tokens per second**, because the batch size can change.

# Part 3: Train it well

## Settings from the GPT-3 paper

| Setting | Value | Reason |
|---|---|---|
| Optimizer | AdamW, betas 0.9 and 0.95 | Faster than simple gradient descent |
| Gradient clipping | Total length at most 1.0 | One bad batch must not shock the model |
| Learning rate | Warm up, then cosine decay to 10% | See the figure |
| Weight decay | 0.1, only on matrices and embeddings | It pulls weights to 0, so the work is shared between many weights |
| Batch size | about 0.5 million tokens | Matches the other settings |

![Learning rate schedule](figures/10-lr-schedule.png)

*Maximum 6e-4, warm-up of 715 steps, 19,073 steps in total.*

Watch the **gradient norm** (its length). It is high in the first steps and then becomes stable. If it climbs, or jumps suddenly, something is wrong. ([2:18](https://youtu.be/l8pRSuU81PU?t=8280))

> [!tip] What does the model learn first?
> At the start, the model learns which tokens never occur. All examples teach this same lesson, so their gradients are almost equal. Later, the examples teach different things. Large batches are useful then. ([2:27](https://youtu.be/l8pRSuU81PU?t=8820))

## Gradient accumulation

A batch of 0.5 million tokens does not fit on one GPU. So use many small batches, add their gradients and then update once.

> [!bug] Divide the loss
> The loss is a *mean* over the batch. If you add 32 small means, the result is 32 times too large. Divide each loss by the number of small batches. Then the gradient is identical to one large batch. ([2:40](https://youtu.be/l8pRSuU81PU?t=9600))

## Many GPUs (DDP)

![Eight GPUs, one model](figures/10-ddp.png)

*[Edit the figure](figures/10-ddp.excalidraw)*

1. Start 8 copies of the program, one per GPU. All have the same model.
2. Each copy reads a **different** part of the data.
3. After the backward pass, the GPUs calculate the **mean of all gradients** and share it.
4. All copies make the same update, so the models stay identical.

With gradient accumulation, share the gradients only after the last small batch. With 8 GPUs, the speed is about 1.5 million tokens per second.

# Part 4: Data and results

**Data.** GPT-2 used text from links on Reddit. That data was never released. The raw web (Common Crawl) is mostly noise, so filters are very important. This video uses 10 billion tokens of **FineWeb-Edu**, where an LLM selected educational pages.

**Evaluation.** The validation loss is one measure. The second is **HellaSwag**: choose the correct end of a story from four options.

- A random guess gives 25%.
- A small model cannot answer "A, B, C or D". So give it each ending separately. Choose the ending with the lowest average loss. ([3:33](https://youtu.be/l8pRSuU81PU?t=12780))
- Even small models improve slowly and visibly on this test, so it gives an early signal.

| Model | Training tokens | HellaSwag |
|---|---|---|
| Random guess | | 25% |
| OpenAI GPT-2 124M | about 100 billion | 29.55% |
| This model, 4 passes over the data (8 hours) | 40 billion | **33.24%** |
| OpenAI GPT-2 XL | about 100 billion | about 49% |

One pass (10 billion tokens, about 2 hours) is already enough to beat GPT-2 124M.

> [!note] Why 10 times fewer tokens? He gives possible reasons, not proof ([3:44](https://youtu.be/l8pRSuU81PU?t=13440))
> - The new data is cleaner.
> - It is mostly English. GPT-2 perhaps also used its capacity for other languages, code and math.
> - Some test questions may be in the training data. He cannot exclude this.

**Open problems that he shows honestly:**

- The loss curve has a strange repeated pattern. The data was probably not shuffled well. Shuffle the documents again for each pass.
- `torch.compile` broke the sampling and the evaluation code.
- The learning rate from GPT-3 is probably too careful. About 3 times higher may work.

**What you have at the end:** a model that completes documents, not a chatbot. To get an assistant, continue with fine-tuning on conversations. See [08 State of GPT](08%20State%20of%20GPT.md).

## Check yourself

> [!question]- You use a vocabulary of 50,304 but the tokenizer has 50,257 tokens. Is this a problem?
> No. The extra tokens never occur. The model learns to give them a probability near 0.

> [!question]- Flash attention does more calculations. Why is it faster?
> It reads and writes the slow memory much less.

> [!question]- Why does each GPU get different data but the same random seed for the model?
> The models must start identical. The data must differ, or all GPUs would calculate the same gradient.

---
Related: [07 Building GPT](07%20Building%20GPT.md) explains each part of the model. [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md) explains why initialization matters. [09 GPT Tokenizer](09%20GPT%20Tokenizer.md) explains the number 50,257. [Training Playbook](../Concepts/Training%20Playbook.md)
