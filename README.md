# GPT-2 from Scratch in C++

This project runs **OpenAI's GPT-2** on your own computer, using only the CPU. You type the start of a sentence and GPT-2 continues it, one word-piece at a time.

It uses no machine-learning library: no PyTorch and no TensorFlow at runtime. All the math GPT-2 does is written by hand in one C++ file ([inference/main.cc](inference/main.cc)), so you can read exactly how a language model turns text into more text.

The design follows the GPT-2 research paper:

> Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever.
> **"Language Models are Unsupervised Multitask Learners."** OpenAI, 2019.
> [Read the paper (PDF)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

---

## What is GPT-2? (in simple words)

GPT-2 is a program that has learned one skill: **guessing the next word.**

Give it `The cat sat on the` and it predicts that `mat`, `floor` or `sofa` are likely next words. Pick one, add it to the text, and ask again. Repeating this hundreds of times produces whole paragraphs.

What the paper says about it:

- **It learned by reading.** OpenAI trained it on **WebText**: about 8 million web pages (40 GB of text) that Reddit users had linked to and upvoted. Nobody labelled anything; the model just read and practised predicting the next word.
- **Guessing well teaches a lot.** The paper's main finding is that, to predict text well, the model picks up grammar, facts and simple tasks (answering questions, translating, summarizing) without being taught them directly. This is what the title means by *"unsupervised multitask learners"*.
- **It comes in four sizes.** The paper trained four models, the largest with 1.5 billion numbers ("parameters"). This project uses the **smallest one** (about 124 million parameters), which runs fine on a normal laptop.

| | Smallest GPT-2 (used here) |
|---|---|
| Layers (transformer blocks) | 12 |
| Size of each word's vector | 768 numbers |
| Attention heads per layer | 12 |
| Vocabulary | 50,257 word-pieces |
| Longest text it can look at | 1,024 word-pieces |

---

## How it works, step by step

Every time the program picks the next word, the text goes through these steps. Each one is a function in [main.cc](inference/main.cc).

### 1. Split text into word-pieces (tokenizer)

Computers can't read words, so text is first cut into **tokens**: common words, or pieces of rarer words. For example, `unbelievable` may become `un` + `believ` + `able`.

GPT-2 uses **byte-level Byte Pair Encoding (BPE)**. The paper chose it because it can handle *any* text (any language, emoji, typos) while keeping common words as single tokens. Each token gets an ID number from 0 to 50,256.

> Code: `tokenize()`, `bpe()`, `detokenize()`

### 2. Turn each token into a list of numbers (embeddings)

Each token ID is swapped for a list of **768 numbers** that stands for its meaning. A second list of 768 numbers is added that says **where** the token is in the sentence (1st, 2nd, 3rd…), because word order matters.

> Code: `getTokenEmbedding()`

### 3. Pass through 12 transformer blocks

This is where the "thinking" happens. Each of the 12 blocks does two things:

- **Attention: "which earlier words matter?"** Every token looks back at the tokens before it and decides which ones are important. In `The animal didn't cross the street because it was tired`, attention helps `it` connect to `animal`. There are 12 **heads**, so it can look for 12 different kinds of connection at once. A token is never allowed to look at words that come *after* it (**causal** attention), because when writing, the future doesn't exist yet.
- **MLP: "think about it."** A small neural network processes each token on its own, using the **GELU** activation function.

Two details from the paper are implemented here:

- **Layer normalization comes first.** The paper moved layer norm to the *start* of each step, and added one more after the last block, compared with the original GPT. This keeps the numbers in a stable range. (`layerNorm()`)
- **Residual connections.** Each step's output is *added* to its input rather than replacing it, so information isn't lost as it travels through 12 layers. (`addVectors()`)

> Code: `transformer()`, `multiHeadAttention()`, `attention()`, `mlp()`

### 4. Score every possible next word

After the last block, the final token's 768 numbers are compared against all 50,257 tokens in the vocabulary. That gives every token a score (a **logit**): higher means more likely to come next.

GPT-2 **reuses the embedding table from step 2** for this comparison (weight tying), so the model doesn't need a second giant table.

> Code: `logitsForLastToken()`

### 5. Pick the next word (top-k sampling)

Always taking the single highest score makes the text boring and repetitive. Instead the program:

1. keeps only the **top 40** candidates (**top-k**, k = 40),
2. adjusts them with **temperature 0.8** (below 1 means slightly safer choices, above 1 means more random), and
3. picks one at random, weighted by its score.

This is the top-k sampling method the paper uses to generate its text samples.

> Code: `sampleTopK()`

### 6. Repeat

The chosen token is added to the text, and everything runs again from step 2 to get the next one. It stops when it has produced the number of tokens you asked for, reaches GPT-2's 1,024-token limit, or produces the special `<|endoftext|>` token.

```
"The cat sat on the"  →  [tokens]  →  [numbers]  →  12 blocks  →  scores  →  pick "mat"
"The cat sat on the mat"  →  ... again ...  →  pick "."
```

---

## Project layout

| Folder | What's inside |
|--------|---------------|
| `inference/` | The C++ program (`main.cc`) that runs GPT-2 |
| `inference/include/` | `json.hpp`, used only to read the tokenizer file |
| `modelLoader/` | A short Python script that downloads GPT-2's trained weights and saves them as text files |
| `weights/` | Where the weights go. The tokenizer is already included; the weight files you generate yourself (step 1 below) |

---

## How to run it

### What you need

- A C++ compiler with C++20 support (`g++`; on Windows, MinGW-w64 or MSYS2)
- Python 3, only once, to download the weights

### Step 1: Get the weights (one time only)

The trained weights (about 1.4 GB as text) are too big for GitHub, so you create them on your own machine. The script downloads GPT-2 from Hugging Face and writes every parameter to `weights/`.

```bash
cd modelLoader
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch transformers
python main.py
```

If you already have the `weights/*.txt` files from someone else, just copy them into the `weights/` folder and skip this step.

### Step 2: Build and run

```bash
cd inference
g++ -std=c++20 -O3 -o gpt2 main.cc -I.
./gpt2                           # Windows: gpt2.exe
```

Run it from inside the `inference/` folder, because it looks for the weights at `../weights/`.

Loading the weights takes a moment. After that:

```
prompt (empty to quit): Once upon a time
num tokens: 30
Once upon a time, there was a ...
```

Press Enter on an empty prompt to quit.

---

## Good to know

- **It's slow on long text.** For every new token the whole sentence is run through the model again from scratch. Real systems save earlier work (a *KV cache*) to avoid this. Keeping it out makes the code easier to follow.
- **Mostly for English.** The tokenizer's first splitting step is a simplified version of GPT-2's and is tuned for ordinary Latin-script text.
- **Small model, small brain.** The 124M model writes fluent-sounding sentences but often drifts off topic or makes up facts. The paper shows that bigger GPT-2 models do noticeably better.

---

## Reference

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI.
https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
