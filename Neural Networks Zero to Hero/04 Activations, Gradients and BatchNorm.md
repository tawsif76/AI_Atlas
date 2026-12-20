---
title: "04 Activations, Gradients and BatchNorm"
date: 2026-12-20
tags: [training, initialization, normalization, debugging]
aliases: [makemore part 3, batchnorm, initialization, dead neuron]
video: P6sfmUTpUmc
---

# 04 Activations, Gradients and BatchNorm

> [!abstract] The idea in short
> A network learns well only if its numbers stay in a healthy range. Values that are too large block the gradients. Values that are too small carry no signal. You can control this with a careful start, or with normalization layers. A few simple plots tell you if the network is healthy.

Video: [Building makemore Part 3](https://www.youtube.com/watch?v=P6sfmUTpUmc) (1 h 56 min)

## 1. First check: is the loss correct at step 0?

Before training, the network knows nothing. It should give all 27 characters the same probability. So you can calculate the expected loss:

$$-\ln(1/27) \approx 3.29$$

The real network starts at **27**. It is **confidently wrong**. The random logits are large, so softmax gives high probabilities to wrong characters. ([0:04](https://youtu.be/P6sfmUTpUmc?t=240))

**Fix:** make the logits small at the start. Set the output bias to 0 and multiply the output weights by 0.01.

> [!tip] Intuition: the hockey stick
> A loss curve that falls very fast at the start looks like a hockey stick. In those steps, the network only makes its weights smaller. That is easy work. With a good start, the network uses all its steps for real learning, and the final loss is better. ([0:11](https://youtu.be/P6sfmUTpUmc?t=660))

Do not set the weights to exactly 0. Small random numbers keep the neurons different from each other.

## 2. Second check: are the neurons saturated?

Tanh changes any number to a value from −1 to 1. The backward pass of tanh multiplies the gradient by $1 - t^2$.

![Tanh and its slope](figures/04-tanh-saturation.png)

- If $t = 0$, all of the gradient passes.
- If $t$ is near 1 or −1, almost nothing passes. The neuron is **saturated**.

> [!tip] Intuition: the flat tail
> In the flat part, you can change the input and the output does not move. So the weights before it have no effect on the loss. No effect means no gradient. ([0:16](https://youtu.be/P6sfmUTpUmc?t=960))

**Dead neurons.** If a neuron is in the flat part for *every* example, it never gets a gradient and never learns. Karpathy calls this "permanent brain damage". ReLU has the same problem, because it is exactly flat below 0. A ReLU neuron can also die during training. One very large update can push it to a place where no example activates it again. ([0:21](https://youtu.be/P6sfmUTpUmc?t=1260))

**Fix:** make the inputs of tanh smaller. Multiply the first weights by 0.2 and the bias by 0.01.

| Change | Validation loss |
|---|---|
| Original | 2.17 |
| Fix the confident logits | 2.13 |
| Also fix the saturated tanh | 2.10 |

This network has only one hidden layer, so it survives a bad start. In a network with 50 layers, these problems multiply and training can fail completely.

## 3. Where does 0.2 come from? Kaiming initialization

Each neuron adds many products of inputs and weights. More inputs give a wider spread. With 10 inputs, the standard deviation grows from 1 to about 3. ([0:28](https://youtu.be/P6sfmUTpUmc?t=1680))

To keep the spread at 1, divide the weights by the square root of the number of inputs (the **fan-in**):

$$\text{std}(W) = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}$$

**Why a gain?** An activation function squeezes the values. The gain is a small push that cancels the squeeze.

| Activation | Gain | Reason |
|---|---|---|
| None (linear) | 1 | Nothing to cancel |
| ReLU | $\sqrt{2}$ | It sets half of the values to 0 |
| Tanh | 5/3 | It squeezes the tails |

![Activations in six layers with different gains](figures/04-gain-histograms.png)

*Six tanh layers with random inputs. With gain 1 the signal shrinks. With gain 3 it saturates. With 5/3 it stays stable.*

A careful start was once critical. Karpathy says it was like the **balance of a pencil on your finger**. Three inventions made it less critical: residual connections, normalization layers, and better optimizers such as Adam. ([0:35](https://youtu.be/P6sfmUTpUmc?t=2100))

## 4. Batch normalization

> [!tip] The insight
> You want the hidden values to have mean 0 and standard deviation 1. So just **make** them that way. Subtract the mean and divide by the standard deviation. These operations have derivatives, so backpropagation still works. ([0:41](https://youtu.be/P6sfmUTpUmc?t=2460))

![Batch normalization in two steps](figures/04-batchnorm.png)

*[Edit the figure](figures/04-batchnorm.excalidraw)*

$$\hat{x} = \frac{x - \mu_{batch}}{\sqrt{\sigma^2_{batch} + \epsilon}} \qquad y = \gamma \hat{x} + \beta$$

- **Step 1** makes each neuron standard over the batch.
- **Step 2** has a learned scale $\gamma$ and shift $\beta$. We want standard values at the *start*, not always. The network can then move the distribution where it needs it.
- $\epsilon$ is a tiny number that prevents division by 0.

Put BatchNorm after a linear or convolution layer and before the activation. Remove the bias of that layer. BatchNorm subtracts the mean, so it removes the bias too. The bias then gets no gradient.

### What happens after training?

With one example, there is no batch. So BatchNorm keeps a **running mean** and a **running variance** during training:

`running = 0.999 * running + 0.001 * current`

Backpropagation does not train these two. They are **buffers**, not parameters. At test time, the layer uses them in place of the batch values. So the layer has two modes: training and evaluation.

> [!warning] The price: examples are no longer independent
> The output for one example now depends on the other random examples in the batch. This adds small random changes. The random changes have one good effect: they make overfitting harder. But this link between examples also causes many bugs. Karpathy's advice is to avoid BatchNorm when you can. Use LayerNorm or GroupNorm instead. ([1:16](https://youtu.be/P6sfmUTpUmc?t=4560))

## 5. Why do we need activation functions?

Without tanh or ReLU, many linear layers together equal **one** linear layer. More depth gives no more power in the forward pass. The activation function is what lets the network learn functions that are not linear. ([1:34](https://youtu.be/P6sfmUTpUmc?t=5640))

## 6. Four plots that show the health of a network

| Plot | Healthy | Problem |
|---|---|---|
| **Activations** per layer | Same spread in all layers. About 5% saturated for tanh. | Spread goes to 0, or most values sit at ±1 |
| **Gradients** per layer | Same spread in all layers | They shrink or grow from layer to layer |
| **Weights and their gradients** | Similar scale between layers | One layer learns much faster than the others |
| **Update ÷ data**, over time | About $10^{-3}$ | Much higher: steps too large. Much lower: steps too small. |

The last plot is the most useful one. It compares the size of each update with the size of the weights:

```python
ud = (lr * p.grad).std() / p.data.std()    # plot log10(ud); aim for about -3
```

Each step should change a weight by about one part in a thousand. ([1:41](https://youtu.be/P6sfmUTpUmc?t=6060))

With BatchNorm, the activations stay healthy even with a bad gain. But the scale of the updates still changes, so you may need a new learning rate. ([1:49](https://youtu.be/P6sfmUTpUmc?t=6540))

> [!note] What limited the result here?
> BatchNorm did not improve the loss of this small model. Optimization was not the limit. The limit was the context of only 3 characters. Always ask what the bottleneck is. ([1:54](https://youtu.be/P6sfmUTpUmc?t=6840))

## Check yourself

> [!question]- Your model has 1,000 classes. The first loss is 40. What is wrong?
> The expected loss is $\ln(1000) \approx 6.9$. The logits are too large at the start, so the model is confidently wrong.

> [!question]- Why does PyTorch code for ResNets use `bias=False` in convolutions?
> A BatchNorm layer follows each one. It subtracts the mean, which removes the bias. BatchNorm has its own bias.

---
Related: This note fixes the model in [03 MLP Language Model](03%20MLP%20Language%20Model.md). [05 Backprop by Hand with Tensors](05%20Backprop%20by%20Hand%20with%20Tensors.md) derives the BatchNorm gradient. [07 Building GPT](07%20Building%20GPT.md) uses LayerNorm and residual connections. [Training Playbook](../Concepts/Training%20Playbook.md)
