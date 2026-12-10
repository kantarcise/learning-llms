# Chapter 2 — Working with Text Data

Notes on Chapter 2 of Sebastian Raschka's *Build a Large Language Model (From Scratch)*, covering text preparation, word and subword tokenization, byte pair encoding (BPE), sliding-window training examples, and the input embeddings fed into a Transformer. See the [author's Chapter 2 code](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02).

## 2.1 Understanding word embeddings

Text stored in a computer is already digital, so turning text into neural-network inputs is not analog-to-digital conversion. The real problem is that raw character or token IDs are arbitrary category labels: ID `12` does not mean a token is “larger” than ID `11` or similar in meaning to ID `13`. An **embedding** solves this by mapping each discrete token ID to a dense, learned numerical vector that a neural network can multiply, add, and adjust through backpropagation.

### Token IDs are addresses; embeddings are vectors

Our [character-log model](../preparation/training-comparison.md) makes the distinction concrete:

```text
Text character    Token ID       Looked-up vector
     j      →        12     →    [0.12, -0.40, 0.08, 0.91, ...]
                                  32 coordinates in total
```

The vector values above are illustrative, not a checkpoint dump. ID `12` is simply the row index in the model's learned embedding table: it selects row `12` without implying magnitude or similarity to neighboring IDs.

The table starts randomly initialized and is updated during training. Looking up a row during a forward pass does not modify it; later transformer blocks turn these starting vectors into contextual representations.

**Vocabulary size tells us how many rows; vector width tells us how many coordinates per row** (see the visual table in the [Learning Glossary](../preparation/glossary.md#embedding-and-vector-width)). Here *vocabulary* means the full set of distinct tokens the tokenizer recognizes (built in §2.2–2.3), and *width* is the chosen length of each token vector. Our [character-log model](../preparation/training-comparison.md) has 25 rows and width 32; our [Cosmopedia model](../preparation/cosmopedia.md) has 49,152 rows and width 256.

No separate embedding service or pretrained embedding model is needed for a GPT-style LLM: its `nn.Embedding` layer lives inside the model and trains end-to-end with the rest of the weights.

!!! tip "Tangent: LLM token embeddings vs. external embedding models and RAG"
    In applied AI you will also hear about **external text-embedding models** (used in search and **RAG**, Retrieval-Augmented Generation). Those serve a different job from a GPT model's internal `nn.Embedding` table:

    - **Inside a GPT-style LLM:** one embedding vector represents a **single token** (`j` or `" world"`), which transformer blocks turn into contextual token vectors to predict the next token.
    - **External embedding models (for RAG / search):** an encoder processes a whole **sentence, passage, or document** into one vector so a retrieval system can find relevant passages and paste them into the LLM's prompt (`Question → retrieve passages → LLM generates answer`).

    Retrieving passages supplies extra prompt context without updating the LLM's weights. See [Claude's RAG for projects](https://support.claude.com/en/articles/11473015-retrieval-augmented-generation-rag-for-projects) and [Anthropic's context-engineering notes](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) for real-world usage.

### Word2Vec and embedding width

[Word2Vec](https://arxiv.org/abs/1301.3781) introduced efficient ways to learn word vectors from relationships between words and their surrounding context (predicting a word from its neighbors, or neighbors from a word). A conventional Word2Vec table gives each word one fixed vector, whereas a Transformer produces different contextual representations for the same word in different sentences.

The embedding **dimensionality** in the book is the same concept as **vector width** above. More coordinates give a representation more capacity, though data, objective, architecture, and compute budget matter too (and individual coordinates do not have fixed human-readable meanings).

For a vocabulary of 25 entries:

| Chosen width | Token embedding table | Stored numbers |
| --- | --- | ---: |
| 32 | 25 × 32 | 800 |
| 64 | 25 × 64 | 1,600 |

Changing width has consequences beyond the embedding table. A square attention projection grows from 32 × 32 = 1,024 weights to 64 × 64 = 4,096 weights when width doubles. This is why width can make later matrix computations grow much faster than the embedding-table size. Vocabulary size and width remain independently chosen dimensions.

## 2.2 Tokenizing text

The examples below follow the [author's section 2.2 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/cdbd33e6d57a71e20ea31434841095fac50cecd8/ch02/01_main-chapter-code/ch02.ipynb).

### Why do we need tokenization?

A **token** is the smallest unit of work an LLM processes: a single character, word, subword piece, or byte chunk (see [Token in the glossary](../preparation/glossary.md#token-vocabulary-and-encoding)).

Because a language model consumes a sequence of vocabulary IDs and scores every possible next ID, we need a consistent rule for **what counts as one position and one prediction unit**. **Tokenization** supplies that rule. Once text is split into token pieces, mapping them to integer IDs turns each piece into a lookup address for the embedding table:

```text
Text → token pieces → integer IDs → embedding vectors → transformer
       this section   section 2.3    section 2.7
```

Characters, bytes, words, and subwords are different choices of unit. Character-level input worked in our first experiment; this section builds a small, inspectable regex word splitter as a stepping stone before BPE in section 2.5.

### Building a first regex tokenizer on *The Verdict*

Start by reading Edith Wharton's short story [`the-verdict.txt`](https://github.com/rasbt/LLMs-from-scratch/blob/cdbd33e6d57a71e20ea31434841095fac50cecd8/ch02/01_main-chapter-code/the-verdict.txt) into a Python string:

```python
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print(len(raw_text))  # 20,479 Python string characters
print(raw_text[:99])
```

UTF-8 decoding creates a 20,479-character string, not tokens or embeddings yet. Next, test a splitting rule on a short sentence before applying it to the whole story:

```python
import re

text = "Hello, world. Is this-- a test?"

# Step 1: split on whitespace only (keeps punctuation attached to words)
re.split(r"(\s)", text)
# ['Hello,', ' ', 'world.', ' ', 'Is', ' ', 'this--', ' ', 'a', ' ', 'test?']

# Step 2: split on punctuation, double hyphens, and whitespace, then drop blanks
result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
# ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']
```

Putting the pattern inside parentheses `(...)` creates a capturing group so `re.split` keeps matched punctuation in the output list, and the list comprehension drops empty and whitespace-only entries. (These punctuation pieces are ordinary text tokens, distinct from special control tokens like `<|endoftext|>` in section 2.4.)

Applying the exact same two lines to `raw_text` splits the entire story:

```python
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]

print(preprocessed[:10])
# ['I', 'HAD', 'always', 'thought', 'Jack', 'Gisburn', 'rather', 'a', 'cheap', 'genius']
print(len(preprocessed))
# 4690
```

Splitting the story produces **4,690 token occurrences** (the sequence length, counting repeated words every time they appear, not the unique vocabulary size). We still have a list of strings; integer IDs come next in section 2.3.

!!! note "Design choices: capitalization and whitespace"
    - **Why keep capitalization?** Lowercasing erases useful distinctions (`May` as a name or month vs. `may` for possibility) and sentence-start clues, so we leave case intact.
    - **Why drop whitespace here (and when not to)?** Stripping spaces simplifies this teaching tokenizer, at the cost of losing exact layout (`a b` and `a\n\nb` produce the same tokens). For code (like Python indentation) or exact text reconstruction, production tokenizers such as BPE preserve whitespace inside tokens rather than discarding it.

## 2.3 Converting tokens into token IDs

A **vocabulary** (stored in Python as a dictionary named `vocab`) is the complete lookup table mapping every distinct token string to a unique integer ID: look up a token string to get its ID. That is the same bridge our character experiment built with its 25 distinct characters.

### Build a vocabulary without rearranging the input

The [author's code](https://github.com/rasbt/LLMs-from-scratch/blob/cdbd33e6d57a71e20ea31434841095fac50cecd8/ch02/01_main-chapter-code/ch02.ipynb) collects the distinct pieces from section 2.2 and gives them a consistent order:

```python
all_words = sorted(set(preprocessed))
vocab = {token: token_id for token_id, token in enumerate(all_words)}
```

`set` removes duplicates, `sorted` orders the distinct strings, and `enumerate` assigns consecutive integers starting at zero. The story has **4,690 token occurrences but 1,130 distinct vocabulary entries** under this tokenizer. Punctuation is included despite the variable name `all_words`.

<figure markdown="1">

[![Vocabulary construction, encode/decode directions, and the separate embedding lookup, illustrated with brown and dog.](../assets/chapter-02/vocabulary-and-tokenizer.svg)](../assets/chapter-02/vocabulary-and-tokenizer.svg)

<figcaption markdown="span">Original companion illustration with invented example text, not a reproduction of the book's figure. Open for a larger view.</figcaption>
</figure>

For simple lowercase words, `brown` sorts before `dog`. More precisely, Python's default string sorting uses Unicode code-point order, not language-aware dictionary order. Uppercase letters and punctuation affect the order too.

**Alphabetical sorting is not required for tokenization.** It gives this example a deterministic assignment. Other tokenizers use their own construction rules and saved mappings. What matters is consistent reuse: the tokenizer's IDs must match the model's embedding rows and output scores. Reordering a vocabulary after training without corresponding model changes breaks that relationship.

Sorting the vocabulary does not sort the story. The input keeps its original order and repetitions; repeated tokens reuse the same ID.

### A tokenizer object holds both directions

Below is a typed adaptation of the author's `SimpleTokenizerV1`, with explanatory docstrings. It uses the same splitting and punctuation-cleanup rules:

```python title="SimpleTokenizerV1 — teaching example"
import re


class SimpleTokenizerV1:
    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {token_id: token for token, token_id in vocab.items()}

    def encode(self, text: str) -> list[int]:
        """Split text and look up IDs; an unknown piece raises KeyError."""
        pieces = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        pieces = [piece.strip() for piece in pieces if piece.strip()]
        return [self.str_to_int[piece] for piece in pieces]

    def decode(self, ids: list[int]) -> str:
        """Join token strings and clean some punctuation spacing.

        This does not restore original whitespace discarded during encoding.
        """
        text = " ".join(self.int_to_str[token_id] for token_id in ids)
        return re.sub(r'\s+([,.?!"()\'])', r'\1', text)
```

A small example we can inspect completely:

```python
tokenizer = SimpleTokenizerV1({"brown": 0, "dog": 1})
ids = tokenizer.encode("dog brown dog")
print(ids)                    # [1, 0, 1]
print(tokenizer.decode(ids))   # dog brown dog
```

The inverse mapping is possible because each vocabulary entry has a unique ID. `encode` includes splitting plus lookup; `decode` includes inverse lookup plus text assembly. Neither method trains embeddings. Our model's separate `nn.Embedding` layer turns those IDs into learned vectors.

When an LLM generates, its forward method returns logits, not text. A selection step chooses a token ID from those scores, and the tokenizer can decode the resulting sequence. This is how the same mapping connects model inputs and generated outputs.

### What if a token is missing?

```python
tokenizer.encode("cat")  # KeyError: 'cat'
```

The lookup fails because this vocabulary has no `cat` entry and V1 has no fallback. A larger word vocabulary covers more cases, but cannot enumerate every new name, typo, compound, or word in every language. Nor should we casually add IDs during inference: the model needs corresponding trained input/output parameters.

!!! tip "Looking ahead: how byte-based tokenizers avoid unknown words"

    Our word-based tokenizer fails when a whole piece is missing from its vocabulary. Byte-based tokenizers such as [tiktoken](https://github.com/openai/tiktoken#what-is-bpe-anyway) can represent unfamiliar text using smaller pieces:

    ```text
    Unicode text → UTF-8 bytes → byte-based tokenization → token IDs
                                                          ↓
                                                 model embedding lookup
                                                          ↓
                                                       vectors
    ```

    For example, `list("ş".encode("utf-8"))` produces `[197, 159]`. These are **two byte values, not token IDs**. Together they encode the Turkish character. The tokenizer may have one token covering both bytes; otherwise, basic byte pieces can represent them.

    **UTF-8 encoding plus coverage of all 256 byte values** provides a route to represent any valid Unicode text. UTF-8 alone does not solve a missing-vocabulary problem. Common byte sequences can be combined into larger tokens for efficiency. Decoding joins the token's byte pieces back together before interpreting the bytes as UTF-8 text.

    This is a preview, not a rule about every tokenizer. Being able to encode a language does not guarantee that the model understands it well, or represents it with few tokens. Section 2.5 develops BPE in more detail.

We can leave the detailed algorithms for the next sections: **2.4 introduces special tokens**, including an unknown-token approach, and **2.5 introduces BPE**. The immediate lesson is why the simple whole-piece lookup needs an explicit policy for missing entries.

## 2.4 Adding special context tokens

To handle unfamiliar words and document boundaries, the book adds two reserved entries to the vocabulary: `<|unk|>` for an unknown piece and `<|endoftext|>` for a text boundary. Adding these two to the 1,130 story tokens gives **1,132 entries**.

These spellings are simply human-readable labels for dedicated integer IDs; the angle brackets carry no magic meaning by themselves.

### Extending the vocabulary: `SimpleTokenizerV2`

Following the [author's section 2.4 code](https://github.com/rasbt/LLMs-from-scratch/blob/cdbd33e6d57a71e20ea31434841095fac50cecd8/ch02/01_main-chapter-code/ch02.ipynb):

```python
all_tokens = sorted(set(preprocessed))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token: token_id for token_id, token in enumerate(all_tokens)}

print(len(vocab))              # 1132
print(vocab["<|endoftext|>"])  # 1130
print(vocab["<|unk|>"])        # 1131
```

A typed adaptation of `SimpleTokenizerV2` replaces missing words with `<|unk|>` instead of raising `KeyError` (and extends the decode cleanup to colons and semicolons):

```python title="SimpleTokenizerV2 — unknown-token fallback"
class SimpleTokenizerV2:
    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {token_id: token for token, token_id in vocab.items()}

    def encode(self, text: str) -> list[int]:
        """Split text and replace missing pieces with the unknown-token ID."""
        pieces = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        pieces = [piece.strip() for piece in pieces if piece.strip()]
        pieces = [
            piece if piece in self.str_to_int else "<|unk|>"
            for piece in pieces
        ]
        return [self.str_to_int[piece] for piece in pieces]

    def decode(self, ids: list[int]) -> str:
        """Reconstruct text; unknown spellings and original whitespace are lost."""
        text = " ".join(self.int_to_str[token_id] for token_id in ids)
        return re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
```

Joining two sample sentences with `<|endoftext|>` shows both new tokens in action:

```python
tokenizer = SimpleTokenizerV2(vocab)
text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(tokenizer.decode(tokenizer.encode(text)))
# <|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.
```

Both `Hello` and `palace` are missing from the story vocabulary, so both collapse into `<|unk|>` and their original spellings are lost.

Notice what `<|endoftext|>` actually does: it tells the model that one text ended and another began, and during generation the serving loop can stop when the model emits that ID. **By itself, `<|endoftext|>` does not block attention across the boundary**; preventing cross-document attention requires explicit attention masking or keeping documents in separate sequences.

!!! note "Does `<|unk|>` learn, and why does it hurt quality?"
    Yes: `<|unk|>` has a normal trainable row in `nn.Embedding`, updated whenever it appears in training inputs. The problem is information loss:

    ```text
    "I saw a zebra" → "I saw a <|unk|>"
    "I saw a comet" → "I saw a <|unk|>"
    ```

    When both `zebra` and `comet` map to the same ID, the model cannot tell them apart. Worse, collapsing many rare words into one `<|unk|>` target can artificially *lower* token cross-entropy while hurting real task accuracy. Always compare models under the same tokenizer and report unknown rates.

### Common special tokens (BOS, EOS, PAD)

Different LLMs reserve different special tokens depending on their training pipeline:

| Role | Purpose | What it does not mean |
| --- | --- | --- |
| Beginning of sequence (`BOS`) | Mark where a sequence starts | Every model must use a distinct BOS ID |
| End of sequence / text (`EOS` / `EOT`) | Mark a boundary; act as a stop signal in generation | Automatically block attention across documents |
| Padding (`PAD`) | Fill unused slots so variable-length examples form a rectangular batch | Represent spaces or source-code indentation |

GPT-2 uses only `<|endoftext|>` (see the [GPT-2 tokenizer config](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer_config.json)), while modern chat models add turn markers (covered in [Chapter 7](07-finetuning-to-follow-instructions.md)).

!!! note "Batch padding vs. source-code indentation"
    ```text
    Example A: [word, word, word, EOS]
    Example B: [word, EOS,  PAD,  PAD]
    ```

    `PAD` only fills unused array positions so shorter examples can share a rectangular tensor with longer ones. Meaningful whitespace (such as Python indentation) is real input content, not disposable padding. During training, padded target positions are excluded from the loss with `ignore_index=-100` (a PyTorch loss sentinel, not a vocabulary ID), as used in our [Cosmopedia experiment](../preparation/cosmopedia.md) and [Chapter 7](07-finetuning-to-follow-instructions.md#73-organizing-data-into-training-batches).

`<|unk|>` gives `SimpleTokenizerV2` a clean fallback, but it discards unfamiliar words. Next, **section 2.5** introduces **byte pair encoding (BPE)**, which avoids unknown words by breaking unfamiliar text down into smaller subword and byte pieces.

## 2.5 Byte pair encoding

Instead of extending our regex tokenizer again, the book uses [tiktoken](https://github.com/openai/tiktoken), an open-source library from OpenAI with a Python interface and a Rust core. We reuse the GPT-2 encoding, including its existing vocabulary and merge rules; we are not training a new tokenizer or loading language-model weights.

### Use an existing encoding

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
text = "Akwirw ier"
ids = tokenizer.encode(text)
print(ids)
print(tokenizer.decode(ids))
```

The interface is familiar from `SimpleTokenizerV2`, but the implementation is more capable: this byte-based encoding represents unfamiliar text with smaller pieces and preserves the original spacing in this example.

For an intentional end-of-text marker:

```python
end_ids = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})
print(end_ids)  # [50256]
```

The permission is explicit because special strings can have control meaning; ordinary `encode` rejects this reserved spelling by default. The large ID is a vocabulary address, not a large numeric input value or a sign of greater importance. It is specific to this encoding. Other encodings can assign different IDs.

### Exercise 2.1: inspect each piece

Run [the exercise script](https://github.com/kantarcise/learning-llms/blob/main/practice/chapter-02/exercise_2_1.py) from the repository root (`tiktoken` is pinned in the `book` group of `pyproject.toml`; no model weights or API key are needed):

```bash
uv run --locked --group book python practice/chapter-02/exercise_2_1.py
```

Verified output with **tiktoken 0.14.0**, encoding **gpt2** (recorded assistant run):

```text
Input: 'Akwirw ier'
IDs: [33901, 86, 343, 86, 220, 959]
Matches expected IDs: True
ID -> raw bytes -> decoded piece
33901 -> b'Ak' -> 'Ak'
   86 -> b'w' -> 'w'
  343 -> b'ir' -> 'ir'
   86 -> b'w' -> 'w'
  220 -> b' ' -> ' '
  959 -> b'ier' -> 'ier'
Decoded: 'Akwirw ier'
Exact round trip: True
End-of-text IDs: [50256]
```

Notice that the repeated `w` reuses ID `86`, the space stays intact as ID `220`, and the unfamiliar string round-trips cleanly without any `<|unk|>` token.

To inspect individual pieces yourself:

```python
for token_id in ids:
    print(token_id, tokenizer.decode_single_token_bytes(token_id))
```

Inspecting raw bytes matters because a single token can hold only part of a multibyte UTF-8 character; always decode the full ID sequence to reconstruct arbitrary Unicode text safely.

### How BPE works: two separate phases

When people say a BPE tokenizer is "trained," they mean a one-time counting-and-merging pass on text, not neural-network gradient training:

1. **Build the tokenizer (once, before model training):** start from base units (for byte-level BPE, all 256 byte values), count adjacent pairs across a corpus, merge the most frequent pair into a new vocabulary entry, and repeat up to a target vocabulary size (e.g., `50,257` for GPT-2). No gradient descent or backpropagation is involved here.
2. **Use the tokenizer (fixed during training and inference):** apply those saved merge rules to new text. Encoding never recounts corpus frequencies or modifies the vocabulary.

See the [tiktoken educational implementation](https://github.com/openai/tiktoken/blob/main/tiktoken/_educational.py) for a concise reference of the merge loop.

!!! tip "Why libraries like `tiktoken` are actively maintained in open source"
    A tiny `encode`/`decode` API hides real engineering work: Rust speed optimizations, edge-case regex and UTF-8 handling, new model encodings, and strict ID stability (faster library releases must never silently change GPT-2's established token IDs). See the [tiktoken changelog](https://github.com/openai/tiktoken/blob/main/CHANGELOG.md).

## 2.6 Data sampling with a sliding window

### From one next-token prediction to many training targets

During generation, a selected token is appended to the input before predicting another. During training, the text already supplies the correct continuation. We can create several next-token tasks from one chunk and compute them together using causal attention.

The [author's section 2.6 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/cdbd33e6d57a71e20ea31434841095fac50cecd8/ch02/01_main-chapter-code/ch02.ipynb) encodes *The Verdict* with GPT-2's tokenizer, then uses `enc_text[50:]` to choose a later starting point for illustration. Dropping those 50 tokens is not a required preprocessing rule.

```python
enc_text = tokenizer.encode(raw_text)
enc_sample = enc_text[50:]
context_size = 4

x = enc_sample[:context_size]
y = enc_sample[1 : context_size + 1]

for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "→", tokenizer.decode([desired]))
```

`x` contains four input IDs; `y` contains four corresponding next-token IDs. The loop displays a growing prefix and its next target. It explains the training tasks, rather than implementing the model's actual training loop.

### An original view of the paired tensors

<figure markdown="1">

[![Three input windows and their one-token-shifted target windows, using verified GPT-2 IDs for an original sentence.](../assets/chapter-02/sliding-window-batches.svg)](../assets/chapter-02/sliding-window-batches.svg)

<figcaption markdown="span">Original companion illustration inspired by Figure 2.13 in Sebastian Raschka's *Build a Large Language Model (From Scratch)*, showing the input/target shift with verified GPT-2 token IDs. Open the SVG for a larger view.</figcaption>
</figure>

The diagram uses `Small models learn from text. We train them one batch at a time.` It displays decoded pieces alongside real IDs, but **the tensors themselves contain integers, not strings**. A leading-space marker makes otherwise invisible spaces visible.

The three examples form a batch with `B=3` examples and `T=4` positions per example. Both input and target tensors have shape `[3,4]`. Targets are correct token IDs, not probabilities or logits. The model will later produce a vocabulary-sized score vector at each position.

Two offsets have different jobs:

- **Target shift = 1:** position `t` predicts the next token at `t+1`.
- **Stride = 4 in the drawing:** the next input window starts four positions later. A smaller stride would create overlapping input windows.

With 15 source tokens and length 4, starts 0, 4, and 8 have complete input/target pairs. Start 12 would need source position 16 for its final target, which is unavailable. This simple implementation drops incomplete windows; two trailing tokens are unused in the diagram.

### Turning the token stream into a PyTorch Dataset (`GPTDatasetV1`)

Now that we know what a single input/target window looks like, we need a clean way to slice an entire text into windows and feed batches to PyTorch during training. The book wraps that slicing logic in a custom `Dataset` class called `GPTDatasetV1`: its constructor encodes the text once, steps across the token IDs with a chosen `max_length` and `stride`, and stores the resulting input/target window pairs in two parallel lists (`self.input_ids` and `self.target_ids`).

Here is a typed adaptation of the author's class, with clearer validation and explicit integer dtype. It expects `torch`, `tiktoken`, and `Dataset` to be imported as shown:

```python title="GPTDatasetV1: teaching example"
import tiktoken
import torch
from torch.utils.data import Dataset


class GPTDatasetV1(Dataset):
    def __init__(
        self,
        txt: str,
        tokenizer: tiktoken.Encoding,
        max_length: int,
        stride: int,
    ) -> None:
        """Precompute paired windows of T=max_length token IDs.

        Each stored tensor has shape [T] and dtype torch.long. No batch
        dimension exists yet. stride controls the gap between window starts.
        """
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be positive")
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        if len(token_ids) <= max_length:
            raise ValueError("Need at least max_length + 1 tokens")

        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        for start in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start : start + max_length]
            target_chunk = token_ids[start + 1 : start + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        """Return the number of paired windows, not tokens or batches."""
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return input/target tensors [T], [T] for example idx."""
        return self.input_ids[idx], self.target_ids[idx]
```

`__init__` runs when constructing the dataset. `len(dataset)` calls `__len__`; `dataset[0]` calls `__getitem__(0)`. These special methods give PyTorch a standard way to ask how many examples exist and retrieve a particular example. There are no neural-network weights, forward passes, or optimizer steps in this class.

Precomputing everything keeps the teaching code easy to inspect, but stores the windows in memory, potentially duplicating overlapping tokens. It is not a claim that this is the best data pipeline for a large corpus. A different implementation could store one token stream and slice on demand.

!!! tip "PyTorch `Dataset` vs. `DataLoader`"
    PyTorch separates storing examples from batching them:

    | Component | Responsibility | Shape in our diagram |
    | --- | --- | --- |
    | `Dataset` | Store or construct examples and return one pair by index | `[4]`, `[4]` |
    | `DataLoader` | Choose examples and collate them into batches | `[3,4]`, `[3,4]` |

    The default collating behavior stacks corresponding tensors: inputs together, targets together. The loader can also shuffle example order and use worker processes; it never shuffles token order inside an example. (See Appendix A.6 in the book for a deeper PyTorch `DataLoader` reference.)

Wrapping `GPTDatasetV1` in a `DataLoader` makes that split concrete (this `dataloader` is the same one used in section 2.8 below):

```python
from torch.utils.data import DataLoader

dataset = GPTDatasetV1(raw_text, tokenizer, max_length=4, stride=4)
dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    drop_last=True,
    num_workers=0,
)

inputs, targets = next(iter(dataloader))
print("Inputs shape:", inputs.shape)    # torch.Size([8, 4])
print("Targets shape:", targets.shape)  # torch.Size([8, 4])
```

Each call to `dataset[i]` returns a single `[4]` input/target pair; iterating over `dataloader` stacks eight pairs into two `[8, 4]` tensors.

### What the loader settings control

The book wraps those two lines in a `create_dataloader_v1` helper with six arguments (`max_length` and `stride` configure `GPTDatasetV1`; the remaining four configure PyTorch's `DataLoader`):

| Setting | Meaning | Concrete example |
| --- | --- | --- |
| `batch_size` | Number of examples collected into one batch | 8 windows of length 4 give inputs and targets of shape `[8,4]` |
| `max_length` | Number of input token positions in each window | 4 input IDs and 4 shifted target IDs; requires 5 source IDs |
| `stride` | Distance between consecutive window starts | Stride 1 starts at 0, 1, 2; stride 4 starts at 0, 4, 8 |
| `shuffle` | Randomize example order when iterating | Does not reorder tokens within an example or separate inputs from targets |
| `drop_last` | Discard the final incomplete batch if true | 10 examples with batch size 4 give batches 4, 4, 2 when false; only 4, 4 when true |
| `num_workers` | Number of worker processes loading examples | 0 loads in the main process (not GPU cores or training threads) |

Dropping an incomplete batch (`drop_last`) is separate from dropping an incomplete trailing window in `GPTDatasetV1`. Window length is also independent of embedding width: `[8,4]` token IDs become `[8,4,D]` after lookup.

??? note "How our Character Logs and Cosmopedia experiments configured batching"
    | Choice in recorded runs | [Character Logs](https://github.com/kantarcise/learning-llms/blob/main/experiments/character-logs/train.py) | [Cosmopedia](https://github.com/kantarcise/learning-llms/blob/main/experiments/cosmopedia/train.py) |
    | --- | --- | --- |
    | Batching | PyTorch `DataLoader` | Direct random indexing (`torch.randint`) on prepared tensors |
    | Examples per full training batch | 16 (276 windows → 17 full + 1 batch of 4) | 4 (sampled with replacement per step) |
    | Input positions per example | 24 | 256 (short final doc windows right-padded, `-100` in loss) |
    | Window-start stride | 1 | 256 |
    | Training order | Shuffled pass through every window per epoch | Random draws with replacement per step |
    | Loader worker processes | 0 | No `DataLoader` |

### Exercise 2.2: window length, stride, and overlap

The [author's reference solution](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/exercise-solutions.ipynb) compares two sliding-window configurations on a token stream (guided illustrative walkthrough below; no independent run on *The Verdict* recorded):

| Setting | First configuration | Second configuration |
| --- | ---: | ---: |
| `batch_size` | 4 | 4 |
| `max_length` | 2 | 8 |
| `stride` | 2 | 2 |

**Window length controls how much we take. Stride controls how far we move the starting position.** To see the difference, trace this illustrative token stream:

```text
[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, ...]
```

With length 2 and stride 2, the first batch has shape `[4,2]` with zero overlap (windows start at positions 0, 2, 4, and 6):

```text
inputs = [              targets = [
    [10, 11],               [11, 12],
    [12, 13],               [13, 14],
    [14, 15],               [15, 16],
    [16, 17],               [17, 18],
]                       ]
```

**Does stride 2 skip predicting `12` after `11`?** No: stride 2 skips the *window* starting at `[11, 12]`, but the first window `[10, 11] → [11, 12]` still trains `context [10, 11] → target 12`. What changes is the set of starting contexts, not every transition.

Now increase `max_length` to **8** while keeping **`stride = 2`**. The window widens, but each new start still advances by only 2 positions (`0, 2, 4, 6`), so adjacent rows overlap by **6 tokens** (`8 - 2`):

```text
inputs = [
    [10, 11, 12, 13, 14, 15, 16, 17],
    [12, 13, 14, 15, 16, 17, 18, 19],
    [14, 15, 16, 17, 18, 19, 20, 21],
    [16, 17, 18, 19, 20, 21, 22, 23],
]

targets = [
    [11, 12, 13, 14, 15, 16, 17, 18],
    [13, 14, 15, 16, 17, 18, 19, 20],
    [15, 16, 17, 18, 19, 20, 21, 22],
    [17, 18, 19, 20, 21, 22, 23, 24],
]
```

Both tensors now have shape `[4,8]` (target shift stays 1, batch size stays 4). In general, `stride == max_length` gives zero overlap, while `stride < max_length` creates overlapping windows.

### Choosing a stride: coverage, context, and repeated work

<figure markdown="1">

![Three successive windows with stride 1 versus stride 4, keeping window length at four.](../assets/chapter-02/stride-comparison.svg)

<figcaption markdown="span">Original illustration. Muted cells show the same source stream; highlighted cells show each input window. These are windows, not batches.</figcaption>
</figure>

Stride equal to window length avoids overlap between input windows. It does **not** mean we predict only once per window. With a 128-token input, we calculate 128 next-token predictions and their losses. Positions halfway or a quarter of the way through the window still participate in training.

Using source-position labels rather than vocabulary IDs:

```text
Input:   positions   0 ... 127
Targets: positions   1 ... 128

Next input:         128 ... 255
Next targets:       129 ... 256
```

The first window includes predicting position 128 from positions 0–127. But the next window predicts position 129 using only position 128; it cannot attend to positions 0–127 from the previous example. **We retain target coverage across these complete windows, but lose earlier context at each new window boundary.** An incomplete tail may also be dropped by the book's dataset implementation.

Overlapping windows can place the same target at different positions with different amounts of preceding context. For example, a window starting at position 64 can predict position 129 with positions 64–128 available. That is a real benefit, but requires extra computation. It does not create new source text.

For a long stream, length 128 with stride 1 creates roughly 128 times as many windows as stride 128, ignoring edges. Increasing stride up to the window length trades these repeated views for faster coverage of distinct text. Increasing it beyond the window length can leave gaps, which is a different tradeoff.

More repetition can encourage overfitting on limited data, but overlap alone does not determine whether a model overfits. Nonoverlapping windows can also be memorized over repeated epochs. Comparing strides at equal epoch counts changes the number of optimizer updates; a controlled comparison should account for processed tokens or training steps as well as validation quality.

!!! tip "Interview takeaway: choosing stride"
    Increasing stride reduces repeated computation and increases distinct-text coverage per training budget; the cost is fewer alternative contexts, especially around window boundaries. Setting `stride == max_length` is a useful efficiency baseline, not a universal optimum.

## 2.7 Creating token embeddings

<figure markdown="1">

![Text becomes token IDs, which select rows from an embedding table before entering the rest of the model.](../assets/chapter-02/token-embedding-pipeline.svg)

<figcaption markdown="span">Original companion illustration inspired by Figure 2.15 in Sebastian Raschka's Build a Large Language Model (From Scratch). The text, toy IDs, and illustrative vectors are ours. Position information is shown explicitly as a later step.</figcaption>
</figure>

**Vocabulary size tells us how many rows. Width tells us how many coordinates per row.**

An embedding table stores one trainable vector for every token ID in the vocabulary. It does not search for words or characters: the tokenizer has already converted text into IDs, and those IDs select rows directly. Our Character Logs tokenizer uses characters; a BPE tokenizer can use whole words, word pieces, punctuation, whitespace, or byte fragments. “Token” is the more precise term here.

The book's example uses six vocabulary entries and three coordinates per vector:

```python
import torch

input_ids = torch.tensor([2, 3, 5, 1], dtype=torch.long)
vocab_size = 6
output_dim = 3

torch.manual_seed(123)  # Make this random initialization reproducible.
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print(embedding_layer.weight)
```

`embedding_layer.weight` is an `nn.Parameter`: a tensor registered as a trainable parameter of the layer. Its shape is `[6,3]`, containing 18 learned numbers. They start randomly initialized, not already trained. Running the example locally produced:

```text
Parameter containing:
tensor([[ 0.3374, -0.1778, -0.1690],
        [ 0.9178,  1.5810,  1.3010],
        [ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-1.1589,  0.3255, -0.6315],
        [-2.8400, -0.7849, -1.4096]], requires_grad=True)
```

These are seeded execution results, unlike the simpler illustrative values in the diagram. Exact random values may differ across environments or PyTorch versions; the lookup and shapes are the point.

**Training changes the embedding values, so the model learns how to represent tokens right from its input layer.** The lookup rule is fixed; the values being looked up are learned.

??? note "Why does the book mention one-hot encoding?"
    Multiplying a one-hot vector by the embedding weight matrix selects the same row as a lookup: zeros eliminate the other rows, and the single one keeps the selected row. This is equivalent to a linear transformation without a bias. Adding a bias would add another vector to the selected row.

    This is a mathematical connection, not an additional step in our model. An embedding lookup obtains the result directly, without constructing the mostly-zero vector or performing unnecessary multiplication. We use the lookup; its stored values remain trainable parameters.

### Looking up single tokens and sequences

Calling the embedding layer with one token ID returns a single row; passing a sequence of IDs returns one row per position in order:

```python
print(embedding_layer(torch.tensor([3], dtype=torch.long)))
```

```text
tensor([[-0.4015,  0.9666, -1.1481]], grad_fn=<EmbeddingBackward0>)
```

ID 3 selects the **fourth row**, because indexing starts at zero. The input `[3]` has shape `[1]`, so the result has shape `[1,3]`: one token, three coordinates. Passing a scalar `torch.tensor(3)` instead gives shape `[3]`. The embedding operation appends the vector-width dimension to the input shape.

`grad_fn=<EmbeddingBackward0>` means PyTorch has recorded this lookup in the computation graph so a later backward pass can route gradients to the selected embedding rows. No backward pass or weight update has happened merely by printing this result. `requires_grad=True` on the parameter means gradients can be tracked for it.

```python
print(embedding_layer(input_ids))
```

```text
tensor([[ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-2.8400, -0.7849, -1.4096],
        [ 0.9178,  1.5810,  1.3010]], grad_fn=<EmbeddingBackward0>)
```

The four IDs select rows 2, 3, 5, and 1 in that order: shape `[4]` becomes `[4,3]`. This is row selection, not multiplication of each ID by a vector. Repeating an ID selects the exact same row at this stage; position information and contextual mixing come next.

### Same tokenizer, different model embeddings

**Two models can share the exact same tokenizer and token IDs while each owning its own learned embedding table.** The tokenizer maps text to IDs; each model maps those IDs to its own learned vectors (and can even choose a different vector width). During inference the stored table stays fixed, while the contextual vectors produced by transformer blocks change with the surrounding input.

### What does greater width buy us?

Increasing vector width gives the model **more representational capacity** (more learned coordinates per token and wider matrices in later attention and feedforward layers). It does not split tokens into finer pieces, and individual coordinates have no fixed human-readable meaning. Greater width also increases VRAM and compute costs.

Vocabulary size and embedding width remain independent choices: GPT-2 uses 50,257 token entries, while width varies by model size (e.g., 768 in GPT-2 Small, 1,024 in GPT-2 Medium, and 12,288 in GPT-3 175B). Our [Character Logs model](https://github.com/kantarcise/learning-llms/blob/main/experiments/character-logs/model.py) uses `nn.Embedding(25, 32)`: inputs of shape `[B,T]` become `[B,T,32]` while the stored table stays `[25,32]`.

## 2.8 Encoding word positions

The book makes a useful bridge: the token lookup tells us **which token**, but not **where it occurs**. For a fixed embedding table, the same token ID always selects the same vector, regardless of its position in the sequence.

Consider **“Fox loves Fox”** with an illustrative word tokenizer that splits on spaces and maps `Fox` to ID 2 and `loves` to ID 3. Both occurrences of `Fox` therefore select the same embedding row. This is a toy mapping, not GPT-2 tokenization: a real tokenizer may distinguish leading spaces and capitalization.

```text
Input text:     Fox loves Fox
Token:              Fox           loves         Fox
Input position:     0             1             2
Token ID:           2             3             2
Token vector:   [0.4,-0.2,0.7] [0.1,0.8,-0.5] [0.4,-0.2,0.7]
                └──── same ID selects the same row ──────┘
```

These are illustrative vectors. The lookup is deterministic for fixed weights; training can change those weights. Repeatable lookup is useful, but it is not itself an encoding of sequence order.

Plain self-attention without positional information or an order-dependent mask does not distinguish sequence order: rearranging the input rows simply rearranges its output rows. A causal mask adds an order-dependent visibility rule (each position sees only itself and earlier positions), but does not attach a position vector or distance directly to each token.

### Add identity and position information

Our Character Logs model uses a second learned table, indexed by **position** rather than token ID. Its implementation is in `experiments/character-logs/model.py`, in `TinyTransformer.forward`:

```python
x = self.token_embedding(token_ids) + self.position_embedding(positions)
```

Both tables produce vectors of the same width. We **add** them coordinate by coordinate; we do not concatenate them:

```text
Same token vector:       [ 0.4, -0.2,  0.7]
Position 0 vector:     + [ 0.1,  0.0, -0.1]
                         -----------------
Starting representation: [ 0.5, -0.2,  0.6]

Same token vector:       [ 0.4, -0.2,  0.7]
Position 2 vector:     + [-0.2,  0.3,  0.1]
                         -----------------
Starting representation: [ 0.2,  0.1,  0.8]
```

All numbers here are illustrative. Width three stays width three. The token identity is the same, but adding the position vector gives each occurrence of `Fox` a distinct starting representation. Both tables are learned during training in GPT-2 and our experiments; other architectures inject position differently.

!!! note "Absolute vs. relative position embeddings"
    Absolute position describes where a token occurs: position 0, 1, 2, and so on. Relative position describes how far one token is from another: one position earlier, two positions later, and so on. Adding a prefix changes absolute positions but preserves distances between the existing tokens.

    Relative-position methods can incorporate distances into attention rather than adding an absolute-position row to each input. They can help transfer relationships across positions, but reliable performance at unseen lengths is not guaranteed. See the [original relative-position attention paper](https://aclanthology.org/N18-2074/).

    A separate distinction is **learned versus fixed** positional information. The original Transformer's sinusoidal encoding is a fixed absolute encoding; GPT-2 uses learned absolute position embeddings. Keep the book's claim scoped to GPT-2 and our implementation rather than assuming all models named GPT use the same design. See [GPT-2 documentation](https://huggingface.co/docs/transformers/model_doc/gpt2) and the [positional-encoding overview](https://github.com/huggingface/transformers/blob/main/docs/source/en/llm_tutorial_optimization.md).

### From a batch of IDs to transformer inputs

The book now increases the width to 256 and uses the existing GPT-2 BPE tokenizer through `tiktoken`; we did not implement that BPE tokenizer ourselves. Its vocabulary contains 50,257 token entries.

<figure markdown="1">

![Token IDs and position IDs select vectors from separate learned tables, which are added to form the transformer input.](../assets/chapter-02/position-embedding-batch.svg)

<figcaption markdown="span">Original companion diagram extending our section 2.7 pipeline. Shapes follow the book's batch-of-eight, length-four example. This depicts data preparation, not the internal layers of a transformer block.</figcaption>
</figure>

With the book's loader configured for `batch_size=8` and `max_length=4`:

```python
# dataloader is the loader from section 2.6, configured as above.
inputs, targets = next(iter(dataloader))
# inputs:  torch.long IDs [8, 4]
# targets: torch.long IDs [8, 4], shifted one token ahead

vocab_size = 50_257
output_dim = 256
context_length = 4

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
token_embeddings = token_embedding_layer(inputs)
# [8, 4] → [8, 4, 256]

position_embedding_layer = torch.nn.Embedding(context_length, output_dim)
positions = torch.arange(context_length)
# positions is [0, 1, 2, 3], shape [4], dtype torch.long.
position_embeddings = position_embedding_layer(positions)
# [4] → [4, 256]

input_embeddings = token_embeddings + position_embeddings
print(input_embeddings.shape)  # torch.Size([8, 4, 256])
```

`iter(dataloader)` creates an iterator over batches; `next(...)` retrieves one batch, consisting of its input and target tensors. `torch.arange(4)` creates **position IDs**, not placeholder embedding vectors. The second lookup retrieves the actual learned vectors.

| Object | Shape | Meaning |
| --- | --- | --- |
| Token embedding weights | `[50_257,256]` | One row per vocabulary token |
| Input IDs | `[8,4]` | Eight examples with four IDs each |
| Looked-up token vectors | `[8,4,256]` | 256 coordinates for every input token |
| Position embedding weights | `[4,256]` | One row per supported position in this example |
| Position IDs | `[4]` | Positions 0 through 3 |
| Looked-up position vectors | `[4,256]` | 256 coordinates for each position |
| Sum supplied to the model | `[8,4,256]` | Identity and position combined, with width unchanged |

**Why can we add tensors with different numbers of dimensions?** PyTorch broadcasts the `[4,256]` position tensor across the batch dimension. Every example gets position vector 0 at its first position, position vector 1 at its second, and so on. Conceptually, for example `b` and position `t`:

```text
input_embeddings[b, t] = token_embeddings[b, t] + position_embeddings[t]
```

The eight examples share one position table, just as they share one token table. We do not learn a different position table for every batch example. The targets remain integer IDs for the later prediction loss; we do not add them to the input embeddings.

Here the supported context length and actual window length both equal four. They need not always match: a model supporting 1,024 positions can process an 8-token prompt by selecting only the first 8 rows of its position table.

## End of chapter

Tracing the full Chapter 2 data-preparation pipeline from raw text to transformer inputs:

```text
Raw text
  → tokenizer
  → token IDs
  → sliding input/target windows
  → batches of IDs ([B, T])
  → token embedding lookup + position embedding lookup
  → input embeddings ready for transformer blocks ([B, T, D])
```

### Key takeaways

- **Tokens are units of text; IDs identify them; embeddings represent them with learned vectors.** Token IDs are lookup addresses, not meaningful magnitudes.
- A tokenizer can be shared across models, while each model owns and trains its own embedding table. **Training changes the embedding values, so the model learns how to represent tokens right from its input layer.**
- Special tokens mark boundaries (`<|endoftext|>`) or missing words (`<|unk|>`), while byte-level BPE eliminates `<|unk|>` by falling back to subword and byte pieces. An end-of-text marker does not by itself block attention across documents.
- Sliding windows produce one-token-shifted targets so every input position contributes a next-token training task. Stride controls window starts; `stride == max_length` avoids overlap while `stride < max_length` trades extra compute for alternative boundary contexts.
- **Vocabulary size sets the rows; vector width sets the coordinates per row.** Adding learned position embeddings distinguishes repeated tokens (`Fox loves Fox`) while preserving width (`[8, 4]` IDs → `[8, 4, 256]` embeddings).

### Questions to carry into Chapter 3

- How do queries, keys, and values transform these input embeddings?
- How does causal masking protect every next-token training task?
- How does attention mix information across positions while preserving vector width?

Next: [Chapter 3 — Coding Attention Mechanisms](03-coding-attention-mechanisms.md).
