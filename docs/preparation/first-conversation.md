# Foundations Primer: From Tokens to Next-Token Predictions

A self-contained walkthrough tracing what happens between a text prompt and a generated token—from tokenization and embeddings through a hand-worked transformer block, causal masking, tensors, and a single training update. Click any linked term to jump straight to its definition in the [Learning Glossary](glossary.md).

## 1. The generation loop

An LLM generates text **one [token](glossary.md#token-vocabulary-and-encoding) at a time**. Given the prompt tokens, the model scores every entry in its vocabulary, selects one next token, appends its integer ID to the sequence, and repeats until it predicts a learned end-of-sequence token or hits a length limit.

```text
Current IDs: [12, 31, 8]
Selected ID: 42
Next IDs:    [12, 31, 8, 42]
```

- **Fixed weights, growing input:** [Model parameters](glossary.md#parameter-weight-bias-and-hyperparameter) stay fixed during inference; only the input sequence grows. Serving engines reuse earlier Keys and Values through a [KV cache](glossary.md#layers-vs-heads-kv-cache-and-grouped-query-attention-gqa) instead of recomputing past positions on every step.
- **Generation stays in IDs:** The loop appends integer IDs directly without decoding to text and re-tokenizing in between. Decoding back to text happens only for display (or streaming).
- **Stopping is learned too:** A period is ordinary punctuation, not a stop signal. A special ending token (such as `<|endoftext|>` or `<|im_end|>`) is a regular vocabulary entry learned with the exact same next-token objective; the serving loop stops when that ID is selected.

## 2. Tokenization: text to integer IDs

A **tokenizer** deterministically maps text to integer IDs from a fixed [vocabulary](glossary.md#token-vocabulary-and-encoding). Tokens can be whole words, subword pieces, spaces, punctuation, or partial UTF-8 bytes—so word count and token count grow together without a fixed 1-to-1 ratio, and neighboring IDs do not imply similar meanings.

Examples run with tiktoken's `cl100k_base` encoding ([tiktoken](https://github.com/openai/tiktoken)):

| Text | Token pieces | IDs |
| --- | --- | --- |
| `hello` | `"hello"` | `[15339]` |
| ` hello` | `" hello"` | `[24748]` |
| `Hello, world!` | `"Hello"`, `","`, `" world"`, `"!"` | `[9906, 11, 1917, 0]` |
| `cat` | `"cat"` | `[4719]` |
| `cats` | `"cats"` | `[38552]` |
| `unbelievable` | `"un"`, `"belie"`, `"vable"` | `[359, 32898, 24694]` |
| `Merhaba dünya!` | `"Mer"`, `"hab"`, `"a"`, `" dü"`, `"nya"`, `"!"` | `[27814, 10796, 64, 52119, 23741, 0]` |

Encoding and then decoding the full ID sequence restores the original text, including spaces and punctuation. Individual tokens can contain partial UTF-8 bytes, so streaming decoders buffer incomplete characters before printing. Spaces and punctuation change how text splits into tokens, but clear intent and context matter far more than formal grammar.

## 3. Stored parameters vs. contextual activations

The model owns a learned [embedding table](glossary.md#embedding-and-vector-width): one row per vocabulary entry, with a fixed width (`emb_dim`). Token ID `1` simply **looks up row `1`** (mathematically equivalent to multiplying a one-hot vector by the table, without ever building the one-hot vector).

A crucial distinction separates **what is stored** from **what is computed for one input**:

| Stored [parameters](glossary.md#parameter-weight-bias-and-hyperparameter) (updated in training, fixed in inference) | Temporary [activations](glossary.md#activation-and-forward-pass) (recomputed per input) |
| --- | --- |
| Embedding table | Input rows looked up for the prompt |
| `WQ`, `WK`, `WV`, `WO`, MLP matrices, LayerNorm scale/shift | `Q`, `K`, `V` vectors, attention outputs, contextual token vectors |

Because the embedding table has only one row per token ID, `bank` retrieves the **exact same initial vector** in both:

- *"I deposited money at the bank."*
- *"I walked along the river bank."*

What makes the representation of `bank` differ later in the network is **[attention](glossary.md#attention-causal-mask-and-projection)** mixing information from surrounding accessible tokens into temporary activations, while the stored `bank` row never changes during inference.

**Illustrative mixing (made-up numbers):** if `money = [10, 0]`, `river = [0, 10]`, and `bank = [2, 2]`, taking half of the preceding vector plus half of `bank` gives:

```text
money bank: 0.5 × [10, 0] + 0.5 × [2, 2] = [6, 1]
river bank: 0.5 × [0, 10] + 0.5 × [2, 2] = [1, 6]
```

**The CNN bridge:** just as a fixed convolutional filter outputs different feature activations when the pixels surrounding a patch change, fixed transformer weights produce different contextual activations at `bank` when the preceding tokens change:

```text
CNN: image     → learned feature layers → linear output layer → class scores
LLM: token IDs → embeddings (vectors)   → transformer blocks  → vocabulary logits
```

## 4. Width, sequence length, and model size

Keep three dimensions separate: **sequence length** (number of token rows), **representation width** (`emb_dim`, numbers per token), and **depth** (number of stacked transformer blocks).

- Ignoring batch, three tokens of width 3 form a `3 × 3` matrix. Appending a 4th token adds a **row** (`4 × 3`), increasing compute and temporary activation memory while leaving the model's stored parameters unchanged.
- Doubling a square projection matrix's width quadruples its parameter count (`3×3 = 9` vs. `6×6 = 36`), so two models with similar depth can have very different parameter counts.

| Model | Parameters | Transformer blocks | Representation width |
| --- | --- | ---: | ---: |
| Llama 3 8B | 8B | 32 | 4,096 |
| Llama 3 70B | 70B | 80 | 8,192 |
| Llama 3 405B | 405B | 126 | 16,384 |
| DeepSeek-V3 (MoE) | 671B total (~37B active/token) | 61 | 7,168 |

Sources: [Meta Llama 3 report, Table 3](https://arxiv.org/html/2407.21783v3) · [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437).

## 5. Picking the next token: greedy vs. sampling

After the final block and final [LayerNorm](glossary.md#layernorm-and-residual-connection), a linear output projection maps the last position's vector to one [logit](glossary.md#logit-softmax-and-probability) per vocabulary entry, and **[softmax](glossary.md#logit-softmax-and-probability)** turns logits into probabilities summing to 1:

```text
“The meal was …”  →  delicious: 45%  |  excellent: 35%  |  tasty: 20%
```

- **Greedy decoding** always picks the highest-probability token (`delicious`).
- **Sampling** draws according to the distribution (e.g. a uniform draw `r = 0.78` in `[0.45, 0.80)` selects `excellent`). Because each selected token becomes part of the context, an early choice shapes all later probabilities.
- **Temperature** scales logits before softmax: lower positive temperature sharpens the distribution toward the top token; higher temperature flattens it; temperature `1` leaves it unchanged; temperature `0` is handled as greedy decoding.

## 6. Hand-worked width-4 transformer block (`money at bank`)

A pre-normalization GPT-style [transformer block](glossary.md#module-transformer-block-and-model) runs two sublayers wrapped in [residual connections](glossary.md#layernorm-and-residual-connection):

```text
x → LayerNorm₁ → causal attention → WO → + x → y
y → LayerNorm₂ → feedforward (expand → GELU → shrink) → + y → block output
```

Below is one complete, simplified pass (single head, width 4, zero dropout, position embeddings omitted, illustrative weights) for `money at bank`:

1. **Token lookup (`3 × 4`):** `money = [3, 1, 3, 1]`, `at = [1, 1, 3, 3]`, `bank = [1, 3, 1, 3]`.
2. **First [LayerNorm](glossary.md#layernorm-and-residual-connection)** (per token, scale `1`, shift `0`; each row has mean 2, variance 1):
   - `money → [1, -1, 1, -1]`, `at → [-1, -1, 1, 1]`, `bank → [-1, 1, -1, 1]`.
3. **Q/K/V projections** (illustrative identity `WQ`, `WK`; diagonal `WV = diag(2, 1, 1, 1)`):
   - `Q` and `K` equal the normalized rows; `V` doubles the first coordinate: `V_money = [2, -1, 1, -1]`, `V_at = [-2, -1, 1, 1]`, `V_bank = [-2, 1, -1, 1]`.
4. **Attention at `bank`** (last position; sees all three keys):
   - Dot products `Q_bank · K`: `[-4, 0, 4]` → divide by `√4 = 2` → `[-2, 0, 2]` → softmax `≈ [0.016, 0.117, 0.867]`.
   - Weighted sum of `V` (with identity `WO`): `≈ [-1.936, 0.734, -0.734, 0.968]`.
5. **First residual addition** (adds the *original pre-normalization* `bank` input):
   - `y = [1, 3, 1, 3] + [-1.936, 0.734, -0.734, 0.968] = [-0.936, 3.734, 0.266, 3.968]`.
6. **Second LayerNorm + [Feedforward](glossary.md#feedforward-network-and-gelu) (`4 → 6 → 4` with [GELU](glossary.md#feedforward-network-and-gelu)) + second residual:**
   - `z = LayerNorm₂(y) ≈ [-1.260, 0.925, -0.698, 1.034]`.
   - Expanding `4 → 6`, applying GELU (smooth nonlinearity so the two linear layers cannot collapse into one), shrinking `6 → 4`, and adding the residual `y` produces the block's updated `bank` vector, which passes into the next block.

### Causal masking at a middle position (`at`)

At position `at` (index 1 of `[money, at, bank]`), `bank` is in the **future** and must be hidden from `at`'s attention—both during generation (when `bank` does not exist yet) and during training (where `bank` is the target to predict):

```text
Scaled Q_at · K scores:  [0, 2,  0]
Apply causal mask:       [0, 2, -∞]   ← exp(-∞) = 0 (a score of 0 would give exp(0) = 1!)
After softmax:           [0.119, 0.881, 0]
Attention output at at:  0.119 × V_money + 0.881 × V_at + 0 × V_bank
```

The [causal mask](glossary.md#attention-causal-mask-and-projection) hides future positions from attention while keeping their token IDs available to the training loop as next-token targets.

### Operation-by-operation shape trace (`3` positions, width `4`, MLP width `6`, ignoring batch)

| Operation in each block | Input → output |
| --- | --- |
| First LayerNorm | `3 × 4 → 3 × 4` |
| Q/K/V projections | `3 × 4 →` three `3 × 4` matrices |
| `Q @ Kᵀ`, scaling, causal mask, softmax | `(3 × 4) × (4 × 3) → 3 × 3` |
| Weighted sum of `V` | `(3 × 3) × (3 × 4) → 3 × 4` |
| `WO` and first residual addition | `3 × 4 → 3 × 4` |
| Second LayerNorm | `3 × 4 → 3 × 4` |
| Feedforward expansion → GELU → shrink + residual | `3 × 4 → 3 × 6 → 3 × 4` |

*(Inspired by [Sezai's Tiny YOLOv3 layer-shape trace](https://gist.github.com/kantarcise/6a2d4993ba1df697f75efa861a69238f).)*

## Why turn character IDs into tensors?

Encoding already produces Python integers, so why wrap them in `torch.tensor`? A [tensor](glossary.md#tensor-shape-and-dtype) is PyTorch's numerical array container—supporting vectorized matrix math, GPU placement, and autograd (`loss.backward()`). As explored in [Sezai's numpyandpytorch repository](https://github.com/kantarcise/numpyandpytorch):

| Implementation | Data container | Matrix multiplication |
| --- | --- | --- |
| Plain Python | Nested lists | Manual nested loops |
| NumPy | Arrays | `x.dot(w1)` |
| PyTorch | Tensors | `x.mm(w1)` |

In our [character-log experiment](training-comparison.md), each stage changes the container and shape:

```text
Text: "job=orde"
  → encode using vocabulary
Python list: [12, 17, 5, 3, 17, 19, 7, 8]
  → stack two examples into torch.tensor
Integer tensor: shape [2, 8] (same IDs, dtype torch.long)
  → embedding lookup
Floating-point vectors: shape [2, 8, 32]
```

## Eight next-token tasks and one weight update

For one 8-character training window—input `job=orde` and shifted target `ob=order`—causal masking lets the model compute **all eight next-character predictions in parallel**:

| Position | Accessible context | Correct next character |
| ---: | --- | --- |
| 0 | `j` | `o` |
| 1 | `jo` | `b` |
| 2 | `job` | `=` |
| 3 | `job=` | `o` |
| 4 | `job=o` | `r` |
| 5 | `job=or` | `d` |
| 6 | `job=ord` | `e` |
| 7 | `job=orde` | `r` |

With batch size `B=2`, length `T=8`, and vocabulary `V=25`, flattening logits `[2, 8, 25] → [16, 25]` and targets `[2, 8] → [16]` pairs every position with its target ID for [cross-entropy loss](glossary.md#target-loss-and-cross-entropy) (`-ln(p_correct)`, averaged over all 16 positions).

### Fresh gradients, persistent weights

Every training step in `experiments/character-logs/train.py` runs four operations ([gradients & optimizer](glossary.md#gradient-backward-optimizer-and-no_grad)):

```python
optimizer.zero_grad(set_to_none=True)
loss = loss_for(model(inputs), targets)
loss.backward()
optimizer.step()
```

1. **Clear `.grad` slots** so the previous batch's gradients do not accumulate into this batch (without touching learned weights or AdamW's running moment averages).
2. **Forward pass + loss** using current weights.
3. **Backpropagation (`loss.backward()`)** computes fresh gradients for this batch without modifying weights.
4. **Optimizer step (`optimizer.step()`)** updates the persistent weights using those gradients (illustrative SGD direction: `new = old - lr × grad`; AdamW additionally tracks per-parameter momentum and variance with decoupled weight decay).

**Core rule:** weights carry learning forward across batches; gradients are recalculated fresh for each batch.

## References

- [Build a Large Language Model (From Scratch)](https://sebastianraschka.com/llms-from-scratch/) · [Official code](https://github.com/rasbt/LLMs-from-scratch)
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Character-Log Experiment](training-comparison.md) · [Cosmopedia Experiment](cosmopedia.md) · [Learning Glossary](glossary.md)
