---
title: "08 State of GPT"
date: 2026-12-20
tags: [llm, rlhf, prompting, agents, rag]
aliases: [RLHF, prompt engineering, SFT, how ChatGPT is trained]
video: bZQun8Y4L2A
---

# 08 State of GPT

> [!abstract] The idea in short
> Part 1 explains how an assistant like ChatGPT is trained, in four stages. Part 2 explains how to use one well. The key is to understand how an LLM "thinks" differently from you. Good prompts compensate for that difference.

Video: [State of GPT](https://www.youtube.com/watch?v=bZQun8Y4L2A) (43 min), a talk at Microsoft Build 2023

> [!warning] This talk is from May 2023
> The ideas are still useful. The facts about specific models, rankings, context lengths and prices are old. Check them before you use them.

# Part 1: How an assistant is trained

![Four training stages](figures/08-training-pipeline.png)

*[Edit the figure](figures/08-training-pipeline.excalidraw)*

| Stage | Data | Result |
|---|---|---|
| 1. Pretraining | Internet text, very large | **Base model**: completes documents |
| 2. Supervised fine-tuning (SFT) | Tens of thousands of ideal answers, written by people | **SFT model**: an assistant |
| 3. Reward modeling | People rank several answers to the same prompt | **Reward model**: gives an answer a score |
| 4. Reinforcement learning (RL) | Prompts, scored by the reward model | **RLHF model**: a better assistant |

Stage 1 uses about **99% of the compute**: thousands of GPUs for months. The other stages use few GPUs for hours or days.

## Stage 1: pretraining

- Mix many sources: web pages, GitHub, Wikipedia, books. Convert them to tokens.
- The model predicts the next token at every position.

> [!tip] Why does next-token prediction teach so much?
> To predict the next token well, the model must understand grammar, facts, style and structure. One simple task forces it to learn a huge number of tasks. ([0:08](https://youtu.be/bZQun8Y4L2A?t=480))

> [!note] More parameters do not always mean a better model
> LLaMA 65B was much stronger than GPT-3 175B. It trained on 1.4 trillion tokens, not 300 billion. ([0:04](https://youtu.be/bZQun8Y4L2A?t=240))

**A base model is not an assistant.** Ask it for a poem and it may answer with more questions. But you can trick it. Write a fake document that begins "Here is a poem about bread and cheese:" and it will complete it.

## Stage 2: supervised fine-tuning

The algorithm does not change. Only the data changes: from large and mixed to **small and high quality**.

## Stages 3 and 4: RLHF

1. The model writes several answers to one prompt.
2. People rank them. The reward model learns to predict these rankings.
3. The model writes new answers. The reward model scores them.
4. Tokens in answers with high scores become more probable. Tokens in answers with low scores become less probable.

> [!tip] Why does RLHF help? To judge is easier than to create
> Try to write a good haiku about paper clips. It is hard. Now look at three haikus and choose the best one. It is easy. Comparisons use human judgment much better than written examples do. This is one possible reason, not a proven fact. ([0:17](https://youtu.be/bZQun8Y4L2A?t=1020))

**The cost:** RLHF models lose variety. If you want many different ideas, a base model can be better. Example: "Here are 7 Pokemon names. Give me more." ([0:18](https://youtu.be/bZQun8Y4L2A?t=1080))

# Part 2: How to use an LLM well

## How you think and how an LLM works

To write "California's population is 53 times that of Alaska", you do many steps. You look for two numbers, use a calculator, check if the result is reasonable, write, delete and write again. The LLM sees only the final sentence. ([0:20](https://youtu.be/bZQun8Y4L2A?t=1200))

| | You | LLM |
|---|---|---|
| Effort | You stop and think at hard points | The same amount of work for each token |
| Self-check | You notice and correct errors | By default, none |
| Knows its own limits | Mostly | By default, no |
| Facts | Limited | Very wide knowledge |
| Working memory | Small | Perfect for everything in the context window |

> [!quote] The central idea
> An LLM is a **token simulator**. It does not want to succeed. It wants to imitate. ([0:29](https://youtu.be/bZQun8Y4L2A?t=1740))

Prompting is how you compensate for these differences.

![Match each weakness with a technique](figures/08-prompting-map.png)

*[Edit the figure](figures/08-prompting-map.excalidraw)*

## Techniques

**1. Give it tokens to think.** It can do only a little work per token. So spread the work over many tokens. Ask it to show its steps, or say "Let's think step by step". ([0:24](https://youtu.be/bZQun8Y4L2A?t=1440))

**2. Let it try more than once.** One unlucky token can send it in a wrong direction, and by default it cannot go back. Take several samples. Then choose the best one or use a majority vote (**self-consistency**).

**3. Ask it to check.** Large models often know that they made a mistake, but only if you ask: "Did you meet the assignment?" ([0:26](https://youtu.be/bZQun8Y4L2A?t=1560))

**4. Build a slow mode.** People have fast, automatic thinking (System 1) and slow, careful thinking (System 2). Token sampling is like System 1. You can build System 2 around the model with code:

- **Tree of Thoughts:** keep several partial answers, score them, and continue the good ones. AlphaGo uses a similar search for moves.
- **ReAct:** repeat *thought → action → observation*. The actions can use tools. This loop is the base of many **agents**.

**5. Ask for quality.** The training data contains bad answers and expert answers. The model can imitate both. Say that you want an expert answer. But do not exaggerate: "IQ 400" can lead it to science fiction. ([0:30](https://youtu.be/bZQun8Y4L2A?t=1800))

**6. Give it tools.** It does not know that it is bad at arithmetic. Tell it when to use the calculator, the code interpreter or the search tool, and how.

**7. Put the facts in the context (RAG).** Retrieval-augmented generation works like this ([0:33](https://youtu.be/bZQun8Y4L2A?t=1980)):

```mermaid
flowchart LR
  D[Documents] --> C[Chunks] --> E[Embeddings] --> V[(Vector store)]
  Q[Question] --> V
  V --> P[Best chunks + question] --> L[LLM] --> A[Answer]
```

> [!tip] Intuition: open book or closed book
> You know much from memory, but you still open the textbook to be sure. The context window is the open book of the model.

**8. Force the format.** Constrained sampling blocks every token that breaks the template. The output is then always valid JSON, for example.

## Fine-tuning

Fine-tuning changes the weights. Methods such as **LoRA** train only small parts of the model, so they are cheaper. SFT is possible for many teams. RLHF is much harder. As of 2023, it was better not to build your own.

## The order of work

1. **First get the best performance.** Use the strongest model and a detailed prompt. Write it as if for a contractor who cannot email you back.
2. Add relevant context. Show examples, do not only describe. Add tools. Use several steps, not one prompt.
3. Fine-tune only when prompting gives no more progress.
4. **Then reduce the cost.** Try smaller models and shorter prompts.

## Limits

LLMs can be biased, invent facts and make errors in logic. They have a knowledge cutoff. Attacks exist, such as prompt injection. As of 2023, the safe choice was to use them in low-risk work, with a person in control. Think of **copilots**, not fully autonomous agents.

## Check yourself

> [!question]- Why does "think step by step" help?
> The model does a fixed amount of work per token. More tokens give it more work before it must give the answer.

> [!question]- Why can you not use the reward model as an assistant?
> It only gives scores to answers. It is a tool for stage 4.

---
Related: [07 Building GPT](07%20Building%20GPT.md) explains the model of stage 1. [09 GPT Tokenizer](09%20GPT%20Tokenizer.md) explains why LLMs fail at spelling and arithmetic. [10 Reproducing GPT-2](10%20Reproducing%20GPT-2.md) shows real pretraining. [Agents](../Agents/Agents.md)
