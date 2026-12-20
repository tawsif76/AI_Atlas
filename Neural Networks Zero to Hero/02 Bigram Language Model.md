---
title: "02 Bigram Language Model"
date: 2026-12-20
tags: [language-models, neural-networks, pytorch]
aliases: [makemore part 1, bigram]
video: PaCmpygFfXo
---

# 02 Bigram Language Model

> [!abstract] The idea in short
> A language model predicts the next token. The simplest one looks at only one earlier character. You can build it by counting, or you can train it as a neural network. Both methods give the same model. Only the neural network can grow.

Video: [Building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) (1 h 58 min)

## 1. One word contains many examples

The data set has about 32,000 names. The model learns to make new strings that sound like names.

The name `emma` is not one example. It gives five, because we add a special token `.` at the start and at the end:

| Input | Target | What it teaches |
|---|---|---|
| `.` | `e` | Names can start with e |
| `e` | `m` | m can follow e |
| `m` | `m` | m can follow m |
| `m` | `a` | a can follow m |
| `a` | `.` | Names can end after a |

A pair of characters in sequence is a **bigram**. A bigram model sees one character and predicts the next. It forgets everything before that.

## 2. Method A: count

1. Make a 27 × 27 table. Rows are the first character. Columns are the second character.
2. Count each pair in the data.
3. Divide each row by its sum. Each row is now a probability distribution.

To make a name, start at `.` and go to its row. Pick a character at random with those probabilities. Go to the row of that character. Repeat until you pick `.` again.

The names are poor. The model can produce `h` as a full name. It does not know that `h` was the first letter. It knows only that a name sometimes ends after h. ([0:33](https://youtu.be/PaCmpygFfXo?t=1980))

> [!tip] Compare with no model at all
> Use equal probabilities for all characters and look at the output. It is pure noise. The bigram output is bad, but it is clearly better. A weak baseline tells you that your model learned something. ([0:35](https://youtu.be/PaCmpygFfXo?t=2100))

## 3. How good is the model? One number

A good model gives a high probability to the real next character. With 27 characters, a random guess gives each one about 4%. Anything above 4% shows that the model learned something.

We build the loss in four steps:

1. **Likelihood:** multiply the probabilities of all real next characters. The result is a tiny number that is hard to use.
2. **Log likelihood:** take the log. A product becomes a sum: $\log(abc) = \log a + \log b + \log c$. The best value is 0.
3. **Negative log likelihood (NLL):** change the sign. Now low is good.
4. **Average:** divide by the number of examples.

$$\text{loss} = -\frac{1}{N}\sum_i \log p(\text{correct next character}_i)$$

![The loss as a function of the probability](figures/02-nll-curve.png)

*A confident wrong answer costs much more than an uncertain one.*

The log does not change which model is best, because log always increases. The bigram model gets a loss of about **2.45**.

> [!warning] Zero counts give infinite loss
> The pair `jq` never occurs in the data. Its probability is 0, so a name with `jq` has infinite loss. The fix is **smoothing**: add 1 to every count. Large fake counts make the distribution more uniform. ([1:00](https://youtu.be/PaCmpygFfXo?t=3600))

## 4. Method B: a neural network

We now make the same model with gradient descent.

![From a character to probabilities](figures/02-softmax-pipeline.png)

*Example for the input `.`. [Edit the figure](figures/02-softmax-pipeline.excalidraw)*

**Input: one-hot encoding.** The number 13 is only the name of a character. It is not an amount, so we must not multiply it by a weight. Instead, use a vector of 27 zeros with a 1 at position 13.

**Network:** one linear layer of 27 neurons. It has no bias and no activation function.

**Output: logits.** The layer gives numbers from −∞ to +∞. Probabilities must be positive and sum to 1. We solve this with a point of view:

1. Read the outputs as **log counts** (logits).
2. Apply `exp`. The numbers are now positive, like counts.
3. Divide by the sum. The numbers are now probabilities.

Steps 2 and 3 together are **softmax**. You can put it on any linear layer to get probabilities. ([1:26](https://youtu.be/PaCmpygFfXo?t=5160))

```python
xenc   = F.one_hot(xs, num_classes=27).float()
logits = xenc @ W                                # log counts
counts = logits.exp()                            # same role as the count table
probs  = counts / counts.sum(1, keepdim=True)
loss   = -probs[torch.arange(num), ys].log().mean()
```

## 5. Why both methods give the same model

> [!tip] Intuition: one-hot times a matrix is a table lookup
> A one-hot vector with a 1 at position 5 selects row 5 of $W$. So the network uses the input to look up a row, exactly like the count table. After training, $e^W$ plays the role of the count table. One method fills the table by counting. The other starts with random numbers and lets the loss guide it. ([1:47](https://youtu.be/PaCmpygFfXo?t=6420))

> [!tip] Intuition: regularization is smoothing
> If all weights in $W$ are 0, every character has the same probability. Add a small penalty $0.01 \cdot \text{mean}(W^2)$ to the loss. This penalty acts like a **spring** that pulls the weights to 0. The data pulls the other way. A stronger spring has the same effect as more fake counts. ([1:50](https://youtu.be/PaCmpygFfXo?t=6600))

## 6. Why use a network at all?

Counting is perfect for one character of context. But the table grows very quickly.

| Characters of context | Rows in the table |
|---|---|
| 1 | 27 |
| 2 | 729 |
| 3 | about 20,000 |
| 10 | about 200 trillion |

A network can take more context without a larger table. From here to the transformer, the output side stays the same: **logits → softmax → NLL → gradient descent**. Only the part that makes the logits changes. ([1:46](https://youtu.be/PaCmpygFfXo?t=6360))

## 7. Tensor traps

> [!bug] The `keepdim` bug
> `P / P.sum(1, keepdim=True)` is correct. `P / P.sum(1)` runs without an error and gives a wrong answer.

PyTorch compares shapes from right to left. It adds missing dimensions on the left.

| | Shape of the sum | PyTorch reads it as | Result |
|---|---|---|---|
| `keepdim=True` | 27 × 1 | A column, copied across | Each **row** sums to 1. Correct. |
| `keepdim=False` | 27 | 1 × 27: a row, copied down | It normalizes the **columns**. Wrong. |

Treat broadcasting with respect. Write down the shapes and check one row by hand. ([0:44](https://youtu.be/PaCmpygFfXo?t=2640))

Other traps:

- `torch.tensor` keeps the data type. `torch.Tensor` always makes floats. Use the lowercase version.
- `F.one_hot` returns integers. Convert to float before you multiply.
- `torch.multinomial` does not put samples back by default. Set `replacement=True`.

## Check yourself

> [!question]- What loss do you expect from a model that guesses with equal probability?
> $-\ln(1/27) \approx 3.30$. Lecture 4 uses this number to find a bad start.

> [!question]- Why do we call the outputs "log counts"?
> After `exp` they are positive, and after we normalize them they are probabilities. Counts in a table go through the same last step.

---
Related: This note uses the training loop from [01 Micrograd and Backpropagation](01%20Micrograd%20and%20Backpropagation.md). [03 MLP Language Model](03%20MLP%20Language%20Model.md) adds more context. [Glossary](../Concepts/Glossary.md)
