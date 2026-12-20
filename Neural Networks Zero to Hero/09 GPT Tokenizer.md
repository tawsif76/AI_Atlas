---
title: "09 GPT Tokenizer"
date: 2026-12-20
tags: [tokenization, llm, debugging]
aliases: [tokenization, BPE, byte pair encoding, minbpe]
video: zduSFxRajkE
---

# 09 GPT Tokenizer

> [!abstract] The idea in short
> An LLM never sees letters. It sees **tokens**: numbers that stand for pieces of text. The tokenizer makes these pieces, and it is a separate program with its own training. Many strange failures of LLMs come from the tokenizer, not from the network.

Video: [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) (2 h 14 min)

## 1. Where the tokenizer sits

![The tokenizer is a translator](figures/09-tokenizer-role.png)

*[Edit the figure](figures/09-tokenizer-role.excalidraw)*

The tokenizer translates text to numbers and back. You train it **once**, before you train the LLM. It can have a different training set. ([0:39](https://youtu.be/zduSFxRajkE?t=2340))

The LLM uses each token number to look up a row in the embedding table.

## 2. Why not use letters or bytes?

| Option | Vocabulary | Problem |
|---|---|---|
| Unicode code points | about 150,000 | Very large, and the standard keeps changing |
| UTF-8 bytes | 256 | The text becomes very long. The context window is limited. |
| **Byte pair encoding** | You choose, for example 100,000 | A good balance |

**UTF-8** turns each character into 1 to 4 bytes. It is the most common encoding on the internet.

> [!tip] The trade-off
> A larger vocabulary gives shorter sequences, so the model sees more text at the same time. But each token is then rarer, so its vector gets less training. The output layer also becomes larger. And if one token holds too much text, the model has less time to "think" about each piece. ([1:45](https://youtu.be/zduSFxRajkE?t=6300))

## 3. Byte pair encoding (BPE)

Find the most common pair of tokens. Replace it with a new token. Repeat.

![Three merges of BPE](figures/09-bpe-merges.png)

*The text gets shorter: 11 → 9 → 7 → 5. The vocabulary grows: 4 → 5 → 6 → 7. [Edit the figure](figures/09-bpe-merges.excalidraw)*

In the real algorithm, you start with the 256 byte values. Each merge adds one token. The number of merges is your choice. New tokens can be merged again, so you build a forest of small trees.

**Training** gives a table of merges: `(101, 32) → 256`, and so on.

**Decode** (numbers to text): replace each token with its bytes, join them, and read them as UTF-8. Use `errors="replace"`, because not every sequence of bytes is valid text. If you see the character `�` in an output, the model made an invalid sequence. ([0:47](https://youtu.be/zduSFxRajkE?t=2820))

**Encode** (text to numbers): start with bytes. Apply the merges **in the order in which they were learned**, because later merges need the earlier ones. ([0:49](https://youtu.be/zduSFxRajkE?t=2940))

```python
def encode(text):
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        pairs = get_stats(tokens)
        pair = min(pairs, key=lambda p: merges.get(p, float("inf")))   # earliest merge
        if pair not in merges:
            break
        tokens = merge(tokens, pair, merges[pair])
    return tokens
```

## 4. What real tokenizers add

**Split first, then merge.** Simple BPE can make separate tokens for `dog.`, `dog!` and `dog?`. This mixes meaning with punctuation. So GPT-2 first cuts the text with a pattern. Letters, numbers, punctuation and spaces go into separate pieces. Merges never cross a cut. ([0:58](https://youtu.be/zduSFxRajkE?t=3480))

**The space belongs to the next word.** `" world"` is one token, with the space inside. Remember this for section 6.

**GPT-4 changes:**

- About 100,000 tokens, not 50,000. The example text needs 185 tokens, not 300.
- Many spaces become one token. Python code is much shorter, so the model sees more code at once.
- Numbers are cut into groups of at most three digits.

**Special tokens** mark structure. They do not come from merges.

- `<|endoftext|>` separates documents. The model must *learn* that this means "forget what came before".
- Chat models use tokens such as `<|im_start|>` and `<|im_end|>` around each message.
- To add a token, add one row to the embedding table and one output to the last layer. You can freeze the rest of the model and train only the new parts. ([1:47](https://youtu.be/zduSFxRajkE?t=6420))

GPT-2 has 256 bytes + 50,000 merges + 1 special token = **50,257** tokens.

## 5. Two libraries

| | tiktoken (OpenAI) | SentencePiece (Google, used by Llama 2) |
|---|---|---|
| Can train | No, only encode and decode | Yes |
| Merges | Bytes | Unicode code points. Rare ones become bytes (**byte fallback**). |
| Karpathy's opinion | Clean | Efficient, but has many settings that can cause errors |

His advice: use the GPT-4 tokens with tiktoken if you can. To train your own, use SentencePiece with great care and copy the settings of a known model. His own repository, `minbpe`, shows the algorithm in clear code.

## 6. Strange LLM behaviour, explained

![One word, two views](figures/09-what-llm-sees.png)

*[Edit the figure](figures/09-what-llm-sees.excalidraw)*

| Problem | Reason |
|---|---|
| Bad at spelling | `.DefaultCellStyle` is one token. The model does not see the letters inside. |
| Cannot reverse a word | Same reason. **Fix:** ask it to list the letters first, then reverse the list. ([1:53](https://youtu.be/zduSFxRajkE?t=6780)) |
| Worse in other languages | The tokenizer saw less text in them. "Hello how are you" has 5 tokens. The Korean version has 15. |
| Bad at arithmetic | Numbers are cut at random places. `127` is one token but ` 677` (with its space) is two. To add, you need to see each digit. |
| GPT-2 is weak at Python | Each space of the indentation was a separate token. It filled the context. |
| A space at the end of the prompt causes bad output | The space should be part of the next token. You already used it, so the model sees something very rare. ([1:59](https://youtu.be/zduSFxRajkE?t=7140)) |
| Strange stop at `<\|endoftext\|>` | The text was probably read as a special token. This can be a security risk. |
| YAML is better than JSON | The same data used 99 tokens in YAML and 116 in JSON. You pay for each token. |

> [!example] The story of SolidGoldMagikarp
> Some strings made GPT models insult the user or speak nonsense. One of them was " SolidGoldMagikarp". It is the name of a Reddit user.
>
> The likely reason: this name was very common in the data of the **tokenizer**, so it got its own token. But it did not appear in the data of the **LLM**. So the vector of this token was never trained. It stayed random, like memory that a program never set. When a user wrote the name, random numbers went into the model. ([2:06](https://youtu.be/zduSFxRajkE?t=7560))

## 7. Tokens are not only for text

You can cut images and video into patches and treat them as tokens. The transformer stays the same. ([1:50](https://youtu.be/zduSFxRajkE?t=6600))

You can also train a few new tokens that replace a very long prompt (**gist tokens**). The model stays frozen. Only the new vectors learn.

> [!quote] His final message
> Do not ignore this stage. It has many sharp edges, also for security and safety. And "eternal glory goes to anyone who can get rid of it". ([2:10](https://youtu.be/zduSFxRajkE?t=7800))

## Check yourself

> [!question]- Why must the tokenizer and the LLM have similar training data?
> If a string is common in one and absent in the other, it gets a token that the LLM never trains.

> [!question]- Is `decode(encode(text))` always equal to `text`? And the other way?
> The first one is. The other way is not, because some token sequences are not valid UTF-8.

---
Related: [07 Building GPT](07%20Building%20GPT.md) uses the simplest tokenizer: one token per character. [10 Reproducing GPT-2](10%20Reproducing%20GPT-2.md) uses the GPT-2 tokenizer. [08 State of GPT](08%20State%20of%20GPT.md) covers other limits of LLMs.
