---
title: "Agents"
date: 2026-12-20
tags: [agents, index]
aliases: [LLM agents]
---

# Agents

> [!abstract] The idea in short
> An LLM alone only predicts tokens. An agent puts the LLM in a **loop** with tools, memory and checks.

This page is the start of the agents section. Its content comes from [08 State of GPT](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md) (May 2023). Add newer sources here.

```mermaid
flowchart LR
  T[Thought] --> A[Action: use a tool] --> O[Observation] --> T
  O --> D[Answer]
```

*The ReAct loop*

## Ideas so far

- **ReAct:** the model writes a thought, does an action and reads the result. Then it repeats.
- **Tools:** the model does not know its own limits. Tell it when to use each tool.
- **Reflection:** the model can find its own errors, but only if you ask it.
- **Tree of Thoughts:** code keeps many partial answers and continues the best ones.
- **AutoGPT:** the model keeps its own list of tasks. In 2023, Karpathy called it interesting but not ready for real use.
- **Safety:** prompt injection is a risk. Keep a person in control.

---
Related: [08 State of GPT](../Neural%20Networks%20Zero%20to%20Hero/08%20State%20of%20GPT.md), [Glossary](../Concepts/Glossary.md)
