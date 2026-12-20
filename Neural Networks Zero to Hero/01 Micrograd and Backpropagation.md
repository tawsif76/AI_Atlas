---
title: "01 Micrograd and Backpropagation"
date: 2026-12-20
tags: [neural-networks, backpropagation, gradient-descent]
aliases: [micrograd, backprop]
video: VMj-3S1tku0
---

# 01 Micrograd and Backpropagation

> [!abstract] The idea in short
> A neural network is a math expression. Backpropagation finds how much each weight affects the loss. Gradient descent then moves each weight a small step to make the loss smaller. All other parts of a training library exist for speed.

Video: [The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0) (2 h 26 min)

## 1. A derivative is a sensitivity

Take a function $f(x)$. Increase $x$ by a tiny amount $h$. The derivative tells you how strongly the output responds.

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

- **Sign:** does the output go up or down?
- **Size:** how strong is the response?
- **Zero:** a tiny change in this input has no effect on the output.

Example with $f(x) = 3x^2 - 4x + 5$ ([0:11](https://youtu.be/VMj-3S1tku0?t=660)):

| Point | Slope | Meaning |
|---|---|---|
| $x = 3$ | 14 | The output goes up fast |
| $x = -3$ | −22 | The output goes down faster |
| $x = 2/3$ | 0 | The output does not respond |

Nobody writes the full derivative of a neural network on paper. The formula would have tens of thousands of terms. We need a method that works in small local steps.

## 2. The computation graph

Micrograd wraps each number in a `Value` object. Each `Value` stores four things:

- `data`: the number
- `grad`: the derivative of the final output with respect to this number. It starts at 0, which means "no effect".
- `_prev`: the values that made this value
- `_backward`: a small function that applies the chain rule for one operation

When you write `L = (a*b + c) * f`, Python builds a graph of these objects.

![Forward values and backward gradients on one graph](figures/01-backprop-graph.png)

*Blue numbers move forward. Red gradients move backward. [Edit the figure](figures/01-backprop-graph.excalidraw)*

## 3. The chain rule, one node at a time

> [!tip] Intuition: the car, the bicycle and the walking man
> A car is 2 times as fast as a bicycle. The bicycle is 4 times as fast as a man. Thus the car is $2 \times 4 = 8$ times as fast as the man. Rates of change multiply. ([0:42](https://youtu.be/VMj-3S1tku0?t=2520))

$$\frac{dL}{dc} = \frac{dL}{dd} \cdot \frac{dd}{dc}$$

A node knows nothing about the full graph. It knows only its inputs, its output and its **local derivative**. During the backward pass, it receives the gradient of its output. It multiplies that gradient by the local derivative and passes the result to its inputs.

**Backpropagation is the chain rule, applied again and again, from the output back to the inputs.** ([0:50](https://youtu.be/VMj-3S1tku0?t=3000))

### What each operation does to the gradient

| Operation | Local derivative | What it does to the gradient |
|---|---|---|
| $a + b$ | 1 and 1 | **Copies** it to both inputs |
| $a \times b$ | $b$ and $a$ | Multiplies it by the **other** input |
| $\tanh(n)$ | $1 - \tanh^2(n)$ | Makes it smaller. Near ±1 it becomes almost 0. |
| $e^x$ | $e^x$ | Multiplies it by the output |
| $x^k$ | $k x^{k-1}$ | Power rule. Division is the case $k = -1$. |

> [!tip] Intuition: a weight with a zero input gets no gradient
> If the input $x_2$ is 0, the weight $w_2$ gets a gradient of 0. A small change in $w_2$ changes nothing, because $w_2$ is multiplied by 0. ([1:07](https://youtu.be/VMj-3S1tku0?t=4020))

## 4. The size of an operation is your choice

You can build tanh from `exp`, `+` and `/`. You can also write tanh as one operation. The gradients are identical. ([1:37](https://youtu.be/VMj-3S1tku0?t=5820))

An operation can be as simple or as complex as you like. It needs only two things:

1. A forward pass: make the output from the inputs.
2. A backward pass: multiply the output gradient by the local derivative.

PyTorch lets you add a new operation in the same way. Each operation is a Lego block.

## 5. Automatic backward pass

**Order matters.** A node can pass its gradient back only after it has received all of it. A **topological sort** puts the nodes in a line so that every arrow points from left to right. Run `_backward` on that line in reverse. ([1:17](https://youtu.be/VMj-3S1tku0?t=4620))

```python
def backward(self):
    topo, visited = [], set()
    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)      # added only after all its children
    build(self)
    self.grad = 1.0             # dL/dL = 1
    for node in reversed(topo):
        node._backward()
```

> [!bug] Gradients must add, not replace
> In `b = a + a`, the node `a` is used twice. If each use *sets* `a.grad = 1`, the second write erases the first. The correct answer is 2. When a value has many uses, its gradient is the **sum** over all of them. Always write `+=`. ([1:22](https://youtu.be/VMj-3S1tku0?t=4920))

## 6. From a neuron to a network

A neuron multiplies each input by a weight, adds a bias, and applies a squashing function:

$$o = \tanh\Big(\sum_i w_i x_i + b\Big)$$

- The **weights** are the strengths of the connections.
- The **bias** is the "trigger happiness" of the neuron. It makes the neuron easy or hard to activate, whatever the input is. ([0:53](https://youtu.be/VMj-3S1tku0?t=3180))
- A **layer** is a set of neurons that work independently on the same input.
- An **MLP** (multi-layer perceptron) is a sequence of layers. Each layer feeds the next.

The demo network has 3 inputs, two layers of 4 neurons, and 1 output. That is 41 parameters.

## 7. Training

The **loss** is one number that tells how bad the predictions are. Here it is the squared error: $\sum (y_{pred} - y_{true})^2$. It is zero only when every prediction is exact.

![The training loop](figures/01-training-loop.png)

*[Edit the figure](figures/01-training-loop.excalidraw)*

```python
for k in range(20):
    ypred = [n(x) for x in xs]                                   # 1. forward
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    for p in n.parameters():                                     # 2. zero grad
        p.grad = 0.0
    loss.backward()                                              # 3. backward
    for p in n.parameters():                                     # 4. update
        p.data += -0.05 * p.grad
```

**Why the minus sign?** The gradient points in the direction that *increases* the loss. We want the opposite direction. ([2:03](https://youtu.be/VMj-3S1tku0?t=7380))

**How large is a step?** The gradient describes only the area near the current point.

- A step that is too small makes training slow.
- A step that is too large lands in an area you know nothing about. The loss can explode. ([2:06](https://youtu.be/VMj-3S1tku0?t=7560))

![Effect of the learning rate](figures/01-learning-rate.png)

*Gradient descent on the curve $f(x) = 3x^2 - 4x + 5$, with three step sizes.*

> [!bug] The bug Karpathy made on camera: no zero grad
> `backward()` adds to `grad`. If you do not reset the gradients, each step also contains all earlier gradients. The demo still worked, because the problem was very easy. The collected gradients acted as a very large step size. On a harder problem, this bug would cause poor training. **A network can have a bug and still seem to work.** ([2:10](https://youtu.be/VMj-3S1tku0?t=7800))

## 8. Micrograd and real libraries

| | Micrograd | PyTorch |
|---|---|---|
| Unit of data | One number | A tensor (an array of numbers) |
| Why | Easy to understand | Parallel math, so it is fast |
| Math | Same | Same |
| Gradients on leaf nodes | Always on | Off by default. Set `requires_grad=True`. |

The full micrograd library has about 150 lines of code. Large models such as GPT use the same principle: forward, backward, update. They use a different loss (cross-entropy) and a better update rule. They also use:

- **Batches:** a random subset of the data for each step, because the full data set is too large.
- **Learning rate decay:** large steps first, small steps near the end.
- **Regularization:** a method to control overfitting.

## Check yourself

> [!question]- Why does a plus node copy the gradient?
> Its local derivative is 1 for each input. Multiplication by 1 changes nothing.

> [!question]- Why do we set `grad = 1` on the output before the backward pass?
> It is the base case. If $L$ changes by $h$, then $L$ changes by $h$, so $dL/dL = 1$. If it stayed 0, all gradients would be 0.

> [!question]- The inputs also have gradients. Why do we not use them?
> The data is fixed. We can change only the parameters.

---
Related: [04 Activations, Gradients and BatchNorm](04%20Activations%2C%20Gradients%20and%20BatchNorm.md) shows what goes wrong with gradients in deep networks. [05 Backprop by Hand with Tensors](05%20Backprop%20by%20Hand%20with%20Tensors.md) repeats this work with tensors. [Glossary](../Concepts/Glossary.md)
