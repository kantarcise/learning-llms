# Learning glossary 🧩

A quick reference built from our preparation questions. Examples use the character-log experiment unless marked illustrative. Explanations are reference material, not claims that every concept has been mastered.

## Reading tensor shapes

| Symbol | Meaning | Our inspection |
| --- | --- | --- |
| B | Batch size: number of examples processed together | 2 |
| T | Input positions per example | 8 |
| D | Vector width: coordinates per token vector | 32 |
| V | Vocabulary size: number of possible token IDs | 25 |

`[B,T] = [2,8]` holds integer IDs. `[B,T,D] = [2,8,32]` holds a vector for each position. `[B,T,V] = [2,8,25]` holds next-character scores. Maximum input length is **24**; it is independent of vector width **32**.

## Corpus

A **corpus** is a collection of text gathered for study or training; its plural is **corpora**. Our six log sequences form a tiny corpus. A corpus does not imply a particular tokenizer or size. Available corpus tokens differ from total tokens processed during training, since training can revisit some examples or stop before covering them all.

## Self-supervised learning

Training where targets are constructed from the data itself. In next-token prediction, the actual next token is the target; people do not manually assign a label to every position. This still uses a loss and parameter updates. It does not mean the model invents its own correct answers.

## Autoregressive generation

**Autoregressive** means predicting the next element using earlier elements of the sequence. In language generation, the model uses its own previously generated tokens as part of the context for later predictions. For example, `the` → `the cat` → `the cat sleeps` illustrates successive token additions; actual token boundaries depend on the tokenizer.

Predict a next token from the preceding context, select it, append it, and repeat. Generated tokens become inputs to later predictions. Model weights stay fixed during this inference loop; generation is not an optimizer update. See the [Chapter 1 illustration](../chapters/01-understanding-large-language-models.md#autoregressive-generation-predict-append-repeat).

## Token, vocabulary, and encoding

A **token** is a unit chosen by the tokenizer. Here it is one Python string character. A **vocabulary** lists all available tokens. An **ID** is a token's integer index in that list, not a measure of its meaning.

**Encoding** maps text to IDs: with vocabulary `["a", "b", "c"]`, `"cab"` becomes `[2,0,1]`. **Decoding** reverses that mapping. Our actual vocabulary maps `j` to 12 and `o` to 17. It is fixed during model training.

## Tensor, shape, and dtype

A **tensor** is PyTorch's numerical array object. It can have zero, one, two, three, or more dimensions; it is not necessarily 3D. **Shape** lists the length of each axis. **dtype** specifies the numerical type; `torch.long` means 64-bit integers, used here for IDs.

`torch.tensor([[12,17],[17,12]])` constructs a tensor of shape `[2,2]`. The numbers retain their values. Tensor creation does not perform embedding lookup. For the list-to-array/tensor bridge, see [Sezai's numpyandpytorch examples](https://github.com/kantarcise/numpyandpytorch) and our [preparation discussion](first-conversation.md#why-turn-character-ids-into-tensors).

## Embedding and vector width

An **embedding** is a numerical vector representing an entry. The token embedding table stores one trainable vector per vocabulary entry. Lookup retrieves the row indexed by a token ID: ID 12 selects the row for `j`.

Illustrative 3-token vocabulary with **vector width 4** (table shape `[3, 4]`):

```text
Token ID    Embedding vector (width = 4 coordinates)
0 ("a")  →  [ 0.21, -0.45,  0.88,  0.12]
1 ("b")  →  [-0.10,  0.64,  0.03, -0.52]
2 ("c")  →  [ 0.77,  0.15, -0.31,  0.40]
```

**The vocabulary size tells us how many rows. The width tells us how many coordinates per row.** Our character-log table has 25 rows, each containing 32 floating-point numbers: shape `[25, 32]`. Width is a chosen hyperparameter; the numbers inside each row are learned parameters.

## Position embedding and context length

A **position embedding** is a vector selected by the position index, rather than token ID. Our table has 24 position rows, each with 32 coordinates. At position 0, the input to the block is `token_table[token_id] + position_table[0]`, added coordinate by coordinate (illustrative width 4):

```text
token_table[12]   = [ 0.20, -0.50,  0.80,  0.10]   ("j")
position_table[0] = [ 0.01,  0.05, -0.02,  0.03]   (position 0)
block input       = [ 0.21, -0.45,  0.78,  0.13]
```

**Context length** here is the maximum supported input length: 24 tokens. The eight-character inspection uses position rows 0–7. Learned absolute position tables are this model's design; other models represent position differently.

## Parameter, weight, bias, and hyperparameter

A **parameter** is a stored number that training can adjust. **Weights** often refer to matrix entries or collectively to model parameters. A **bias** is a learned offset, such as the `b` in a linear transformation:

```text
weight w = 2.0, bias b = -0.5   (learned parameters, updated during training)
input  x = 3.0  →  y = w × x + b = 2.0 × 3.0 + (-0.5) = 5.5
```

Embedding coordinates and LayerNorm scale/shift are parameters too. A **hyperparameter** is a configuration choice set before training, such as width 32, context length 24, or learning rate 0.003. Our embedding tables start randomly; not every parameter does (LayerNorm scales start at one and shifts at zero).

## Activation and forward pass

An **activation** is a temporary value computed while processing an input, such as a retrieved embedding or an attention output. It is not a newly stored learned parameter:

```text
Stored weight W = [[1, 0], [0, 2]]   (saved in the checkpoint)
Input x         = [3, 4]
Activation y    = x @ W = [3, 8]     (temporary result for this input only)
```

A **forward pass** computes outputs from inputs using current parameters. It does not itself update our model's weights. `model(token_ids)` runs the model's `forward` through PyTorch's module-call machinery.

## Logit, softmax, and probability

A **logit** is a raw prediction score before softmax. It can be negative, exceed one, and need not sum to one with the other scores. Higher logits correspond to higher probabilities within the same prediction.

Illustrative three-token vocabulary `["a", "b", "c"]`:

```text
Logits:                 [0,       1,       2]
After softmax:          [0.0900,  0.2447,  0.6652]  (rounded)
Highest-scoring token:   c
```

**Softmax** converts scores into positive probabilities summing to one: `p_i = exp(score_i) / sum(exp(scores))`. A deliberately masked score of negative infinity gives probability zero. Applying softmax does not select a token; selection is another step.

Our model returns `[2,8,25]` logits: 25 candidate next-character scores for each of eight positions in each of two examples. The cross-entropy function accepts logits directly, so we do not softmax before passing scores to it.

## Target, loss, and cross-entropy

A **target** is the correct answer used to score a prediction. For input `job=orde`, shifted targets are `ob=order`. At input position 3 (`=`), the correct next character is `o`.

**Loss** measures prediction error. **Cross-entropy** for one target is `-log(probability assigned to the correct token)`. A correct-token probability of 0.5 gives loss about 0.693; 0.1 gives about 2.303 (natural logarithm). Our batch loss averages over its target positions. We can compute validation loss without updating weights.

## Gradient, backward, optimizer, and no_grad

A **gradient** describes how a small change in a parameter affects loss locally. `loss.backward()` calculates gradients through the recorded operations. `optimizer.step()` uses gradients to update parameters. They are separate operations.

`torch.no_grad()` disables tracking operations for a later backward pass in its scope; predictions and loss can still be computed. `model.eval()` instead changes the behavior of certain layers, such as dropout. It does not itself disable gradient tracking.

## Attention, causal mask, and projection

**Attention** combines value vectors using mixing amounts derived from query–key scores. Q, K, and V are temporary vectors computed with learned projection matrices. **Projection** here means a learned linear transformation, not necessarily a geometric orthogonal projection.

For `[B,T,D]` queries and keys, `Q @ K.transpose(-2,-1)` gives `[B,T,T]` scores: each query compared with each key. `-2` and `-1` refer to the last two axes. A **causal mask** blocks future keys, so position t can access positions 0 through t while still predicting the token after t (illustrative `3 × 3` scores, rounded):

```text
Raw 3×3 scores:          After causal mask:        After softmax:
[ 1.0,  2.0,  0.5 ]      [ 1.0,  -∞,   -∞  ]      [ 1.000, 0.000, 0.000 ]
[ 0.0,  2.0,  1.0 ]  →   [ 0.0,  2.0,  -∞  ]  →   [ 0.119, 0.881, 0.000 ]
[ 0.5,  1.0,  1.5 ]      [ 0.5,  1.0,  1.5 ]      [ 0.186, 0.307, 0.506 ]
```

## LayerNorm and residual connection

**LayerNorm** normalizes a token's coordinates using their mean and variance (with a small stabilizing epsilon), then applies learned scale and shift. The two norms inside our block have separate parameters. For an illustrative vector `[2, 4]` (mean `3`, std `1`, scale `1`, shift `0`), LayerNorm outputs `[-1, 1]`.

A **residual connection** adds an update to the incoming representation: `y = x + attention(norm1(x))`. For example, if incoming `x = [2.0, 4.0]` and the attention update is `[0.3, -0.5]`, the output is `[2.3, 3.5]`. The shortcut carries `x` unchanged to the addition. Here `x` already includes token and position embeddings.

## Feedforward network and GELU

Our **feedforward network** applies `Linear(32,64) → GELU → Linear(64,32)` to each position, sharing weights across positions. It does not mix positions. **GELU** is a smooth nonlinear activation function: unlike ReLU's hard zero for negative numbers, GELU maps `-2 → -0.046`, `0 → 0.000`, and `2 → 1.954` (rounded). The feedforward update is added through the second residual connection: `z = y + feedforward(norm2(y))`.

## Module, transformer block, and model

An `nn.Module` is a PyTorch component that can contain parameters and child modules. It is distinct from a Python module meaning a source file such as `model.py`.

Our **transformer block** contains attention, feedforward, two LayerNorms, and two residual additions. Our **model**, `TinyTransformer`, contains the embedding tables, one such block, final LayerNorm, and vocabulary projection. A block is one component of the complete model.

## Floating-point precision: FP32, TF32, FP16, and BF16

**Floating-point precision** is how many significant digits—and how much accuracy—a computer can store when representing real (fractional, very large, or very small) numbers in a finite number of bits. It exists because real numbers are infinite while computer memory is finite: by letting the decimal (binary) point "float" like scientific notation, one compact format can represent both microscopic gradients and huge numbers, at the cost of small rounding approximations (such as `0.1 + 0.2 = 0.30000000000000004` in binary float—which is why financial systems use exact decimal/integer math, whereas scientific computing uses 64-bit `FP64` and machine learning trades extra digits for speed and VRAM).

Following the IEEE 754 pattern, a floating-point number is stored in binary scientific notation: `± (mantissa) × 2^(exponent)`. For example, `6.5` in binary is `110.1₂ = 1.101₂ × 2²` (sign `+`, mantissa `1.101₂ = 1.625`, exponent `2`).

- **Sign bit:** positive or negative.
- **Exponent bits** set the **range** (how giant or tiny a number can be before overflowing to `inf`/`NaN` or underflowing to `0`).
- **Mantissa (significand) bits** set the **decimal sharpness** (how many significant digits are kept).

| Format | Stored size | Sign \| Exp \| Mantissa | Max value | Role in LLM training and serving |
| --- | :---: | :---: | :---: | --- |
| **FP32** | 4 bytes | `1 \| 8 \| 23` | `3.4 × 10³⁸` | Standard baseline: huge range and fine decimals, heavy on VRAM and bandwidth. |
| **FP16** | 2 bytes | `1 \| 5 \| 10` | `65,504` | Half the memory, narrow range; training gradients can overflow to `NaN` or underflow to `0` without loss scaling. |
| **BF16** (*Brain Floating Point 16*) | 2 bytes | `1 \| 8 \| 7` | `3.4 × 10³⁸` | Invented by Google Brain for TPUs: shares FP32's 8-bit exponent and reduces the mantissa to 7 bits. Keeps FP32's full range while halving memory and running on Tensor Cores. |
| **TF32** (*TensorFloat-32*) | 4 bytes (in RAM) | `1 \| 8 \| 10` *(compute)* | `3.4 × 10³⁸` | NVIDIA Ampere (RTX 3090+) Tensor Core mode: stores FP32 in memory and trims the mantissa to 10 bits on the fly during matrix multiplication. |

**Three concrete bridges for why BF16 is popular in LLMs:**

1. **Same simple numbers, tiny rounding on messy ones (`6.5` vs. `π`):** `6.5 = 1.101₂ × 2²` only needs 3 mantissa bits, so FP32, FP16, and BF16 all store `6.5` identically. For `π = 3.14159265...`, BF16 keeps FP32's sign and 8-bit exponent with a 7-bit mantissa:
   - **FP32** (`1 | 8 | 23`): `0 | 10000000 | 10010010000111111011011` → `3.1415927`
   - **BF16** (`1 | 8 | 7`): `0 | 10000000 | 1001001` → `(1 + 1/2 + 1/16 + 1/128) × 2 = 3.140625` (**0.031%** error)
2. **Range vs. rounding—and rounding vs. truncation (`70,000` and `10⁻⁸`):** Running out of *exponent* range is catastrophic: in **FP16** (max `65,504`), an activation of `70,000` overflows to `inf` (and `inf / inf` becomes `NaN`, poisoning the next matmul) while a tiny `10⁻⁸` gradient underflows to `0.0`. In **BF16**, `70,000` stays finite and `10⁻⁸` stays non-zero. Casting `70,000` in PyTorch also illustrates **rounding vs. truncation**: `torch.tensor(70000.0).to(torch.bfloat16)` rounds to nearest even and gives `70,144`, whereas clearing the bottom 16 bits of the FP32 representation by hand (truncation) gives `69,632`.
3. **The ruler analogy:** think of the **exponent** as the *span* of a ruler (can it measure both an ant and a skyscraper?) and the **mantissa** as the *tick marks* (millimeters vs. nanometers). Neural networks process both tiny gradients and large activations, so they need the wide span (8-bit exponent) more than 23-bit mantissa detail. For weight storage, halving from 4 bytes to 2 bytes is what lets `Qwen2.5-7B-Instruct` fit in `~14.25 GiB` of BF16 weights on a 24 GiB RTX 3090 instead of `~28.5 GiB` in FP32 (comparing BF16 vs. FP32 answer quality would require a separate evaluation).

## FlashAttention and PyTorch SDPA

Naive self-attention computes `Q @ Kᵀ`, writes the full `[B, n_heads, T, T]` score matrix to GPU VRAM (HBM), reads it back for `softmax`, writes it again, reads it for `@ V`, and keeps copies in VRAM until backpropagation. Because `[B, n_heads, T, T]` grows quadratically with sequence length (`O(T²)`), long prompts quickly exhaust VRAM.

**FlashAttention** computes the **exact same mathematical attention output** without ever materializing that `T × T` matrix in VRAM. Just as a CPU has fast L1/L2 caches in front of main RAM, a GPU has tiny, much faster on-chip **SRAM** in front of VRAM. FlashAttention loads small **tiles** (slices of tokens, e.g. 64–128 at a time) of `Q`, `K`, and `V` into SRAM, computes the exact softmax incrementally tile by tile, and writes only the final `[B, n_heads, T, d_head]` output back to VRAM (recomputing tiles in SRAM during backprop instead of storing the `T × T` matrix). Memory drops from `O(T²)` to `O(T)` and avoids repeated VRAM round-trips (the exact runtime speedup on our RTX 3090 is a benchmark to measure directly).

**PyTorch SDPA** (`torch.nn.functional.scaled_dot_product_attention`) is the built-in abstraction that dispatches to fused attention kernels—such as FlashAttention-2 on Ampere+ GPUs (including the RTX 3090)—depending on device, dtype (FlashAttention-2 requires **FP16 or BF16**; FP32 tensors use non-FlashAttention backends), and input configuration. Our GPT decoder uses `is_causal=True`, while fused attention also supports noncausal workloads.

## LoRA (Low-Rank Adaptation)

**LoRA** adapts a pretrained model without updating its full weight matrices. Every pretrained linear weight `W` is frozen (`requires_grad=False`), and a small trainable side branch of two skinny matrices `A` (`d_in × r`) and `B` (`r × d_out`) is added in parallel: `y = Wx + α((x @ A) @ B)`. For a `1,024 × 1,024` weight matrix (`1,048,576` parameters), rank `r = 16` adds only `1,024 × 16 + 16 × 1,024 = 32,768` trainable parameters (32× fewer). Initializing `B` to all zeros ensures `A @ B = 0` at step 0, so training starts from the exact pretrained behavior without random noise.

Even though all frozen base weights stay in GPU memory, LoRA cuts training VRAM sharply because FP32 AdamW stores **16 bytes per trainable parameter** across four buckets: weights (`4 B`), gradients (`4 B`), first moment `m` (`4 B`), and second moment `v` (`4 B`). Freezing the base weights eliminates the last three buckets (`12 B/param`) for ~98% of the model.

## Latency vs. throughput

Think of a coffee shop:

- **Latency** is how long one customer waits from walking in the door until their drink is in hand. In LLM serving, we split this into **TTFT** (*time to first token*: wait until the first piece of text streams back), **TPOT** (*time per output token*: spacing between subsequent tokens), and **total request time**.
- **Throughput** is how many customers the shop serves in a day—in LLM serving, aggregate **requests per second** or **output tokens per second** across all concurrent callers.

In our RTX 3090 vLLM baseline, **continuous batching** raised output **throughput** sharply while keeping per-user **decode TPOT** nearly flat (`21.4 → 22.9 ms` across `c=1 → 16` in Sweep A, and `21.1 → 22.5 ms` in Test D), because one `14.25 GiB` BF16 weight read is amortized across the batch. **Prefill TTFT**, however, still rises when concurrent prompts contend for compute (`38.5 → 106.5 ms` p95 in Sweep A; `340.0 → 1,021.8 ms` p95 in Test D).

## Layers vs. heads, KV cache, and Grouped-Query Attention (GQA)

A Transformer mixes **sequential** depth with **parallel** width:

- **Layers are sequential (vertical):** Layer 2 waits for Layer 1's output, Layer 3 waits for Layer 2, and so on (24 layers in GPT-2 Medium; 28 layers in Qwen2.5-7B-Instruct).
- **Heads are parallel lanes inside each layer (horizontal):** Inside each attention block, the layer projects each token into `Q`, `K`, and `V`, splits those projected vectors into parallel heads (e.g., `16 × 64 = 1,024` in GPT-2 Medium), runs attention on each head in parallel, concatenates the head outputs, and applies an output projection before the residual addition and MLP.

During autoregressive decoding, only the newly fed token asks a question (`Q`): for example, after tokens `1..4` have been processed and token 5 has been generated, feeding token 5 back in to predict **token 6** projects `(Q₅, K₅, V₅)`, appends `(K₅, V₅)` to the **KV cache** so `Q₅` attends to `K₁..₅` and `V₁..₅` (all `positions <= 5`), and then discards `Q₅` while keeping `(K₅, V₅)`. Because every layer has its own learned `W_key` and `W_value` projections, each cached token stores a `(K, V)` pair at every layer.

In classic **Multi-Head Attention (MHA)** (such as GPT-2), `Q`, `K`, and `V` all have the same number of heads. **Grouped-Query Attention (GQA)** keeps all query heads while projecting `K` and `V` to fewer heads shared across groups—in `Qwen/Qwen2.5-7B-Instruct`, `Q` projects to width `3,584` (**28 query heads × 128**) while `K` and `V` project to width `512` (**4 KV heads × 128**, 7 query heads per KV group), shrinking the KV cache by **7×**:

```text
Bytes / token = 2 (K, V) × 28 layers × 4 KV heads × 128 head_dim × 2 B (BF16)
              = 57,344 bytes = 56 KiB / token
```

In our RTX 3090 vLLM baseline (reported as `4.48 GiB` in vLLM logs; `5,241` 16-token blocks × `896 KiB` = `4.478 GiB`), `56 KiB/token` fits **83,856 tokens**. With 28 KV heads instead of 4 (`392 KiB/token`, 7× larger), the same pool would hold only `~11,980` tokens (`748` 16-token blocks = `11,968` usable tokens).

## PagedAttention and Automatic Prefix Caching

Contiguous KV-cache allocators suffer from two classic OS memory problems depending on how they size each reservation:

- **Internal fragmentation (fixed max-length slabs):** reserving one contiguous `max_model_len` slab up front per user (`8,192 × 56 KiB = 448 MiB` on Qwen2.5-7B) wastes **99.5%** of the slab (`8,152` unused slots) for a 40-token total sequence until the request finishes—capping a `4.48 GiB` pool at 10 concurrent users.
- **External fragmentation (variable-sized contiguous buffers):** reserving a contiguous buffer tailored to each request's length leaves mixed-size non-adjacent holes in VRAM as requests finish, so a new request can fail to fit even when total free memory is sufficient.

**PagedAttention** (used by vLLM) borrows virtual-memory paging from operating systems: it slices the KV-cache pool into fixed-size **physical blocks (pages)** (16 tokens per block under vLLM V1's default CUDA FlashAttention backend, `16 × 56 KiB = 896 KiB/block`) and gives each request a **page table** mapping logical token blocks to non-contiguous physical blocks allocated on demand. At most 15 tokens are wasted on a request's final partial block, and freed pages return directly to the global pool with zero external fragmentation.

Because causal attention only looks backward, prefix KV states are mathematically independent of later tokens. With page tables already in place, **Automatic Prefix Caching** matches **chained token-ID block hashes** at **complete 16-token block boundaries** and points new requests' page tables at the existing read-only physical blocks instead of recomputing or duplicating them. Any trailing tokens beyond the last complete shared block—plus the unique suffix and generated output—occupy private trailing blocks (illustrative example):

```text
Physical KV pages in VRAM:
  Pages #0..#261  →  KV cache of [shared 4,192-token document prefix]  (computed once)
  Pages #262..    →  private trailing blocks for "Summarize section 1." + output
  Pages #263..    →  private trailing blocks for "What is the budget?" + output

Request 1 page table:  [ #0, #1, ..., #261, #262, ... ]
Request 2 page table:  [ #0, #1, ..., #261, #263, ... ]  ← reuses #0..#261; prefills only the tail
```

## Prefill vs. decode (and the hardware roofline)

Every LLM request runs in two distinct phases, giving `Total time ≈ TTFT + (output_tokens - 1) × TPOT` (for `output_tokens >= 1`; if `output_tokens == 1`, there are zero decode steps):

- **Prefill (drives TTFT):** processes the uncached prompt tokens in parallel to populate the KV cache and emit the **first** output token.
- **Decode (drives TPOT):** generates output tokens `2..N` one token at a time in an autoregressive loop, streaming the model weights, reading the KV cache, and appending each new token's `(K, V)` on every step.

Think of a **freight truck** (GPU VRAM memory bandwidth, `936 GB/s` theoretical peak on an RTX 3090) delivering weights to a **factory** (dense BF16 Tensor Core compute, `71 TFLOPS` peak with FP32 accumulate on an RTX 3090):

- **Decode at `c=1` is memory-bandwidth-bound ("waiting on the truck"):** emitting 1 token requires streaming all `14.25 GiB` (`~15.3 GB`) of Qwen2.5-7B BF16 weights from VRAM (`15.3 GB ÷ 936 GB/s ≈ 16.3 ms` weight-read lower bound at peak bandwidth, before KV-cache traffic, activations, kernel/scheduler overhead, and LAN SSE overhead—compared to our client-measured `21.4 ms` p50 TPOT), while the math for a single token leaves Tensor Cores mostly idle. Under **continuous batching** (`c=16` in Sweep A), vLLM amortizes that single weight read across up to 16 concurrent decoding requests—scaling aggregate output throughput **13.6×** (`46.4 → 630.6 tok/s`) while per-user p50 TPOT rose only **7%** (`21.4 → 22.9 ms`).
- **Long prefill is compute-bound ("waiting on the factory"):** reading the weights still takes `~16.3 ms`, but crunching thousands of prompt tokens at once saturates dense BF16 Tensor Core compute. On our RTX 3090, a truly cold `4,227`-token prompt (Test C Request 1, using a fresh prefix) took **`1,023.5 ms` TTFT** (~62 TFLOPS sustained near the 71 TFLOPS dense ceiling), while Sweep B's `4,203`-token run (`543.7 ms` server prefill, `queue_mean = 0.1 ms`, `0` preemptions) partially reused `~1,664` prefix-cached tokens from the preceding `w=1000` step—prefilling `~2,539` uncached tokens at ~66 TFLOPS.

## Data parallelism (DP) vs. tensor parallelism (TP)

- **Data parallelism (`DP=2`):** runs two independent full copies of the model (one per GPU) behind a load balancer. It scales aggregate **throughput** up to `2×` under concurrent load (subject to load balance and cache locality), but does **not** lower single-request latency when there is no queue (`queue_mean = 0.1 ms`).
- **Tensor parallelism (`TP=2`):** splits a single model's layers (attention heads and MLP weights) across two GPUs so both chips crunch the **same** request in parallel and **pool both GPUs' VRAM for one model instance** (provided the model's KV heads divide cleanly, e.g., `4` KV heads → `2`/GPU). `TP=2` can lower both single-request prefill latency and decode weight-read latency, minus inter-GPU synchronization overhead (two AllReduces per layer—56 per step across 28 layers—which adds substantial latency over consumer PCIe without NVLink).

## Scheduler step, chunked prefill, and production prefix caching

In vLLM V1, one **scheduler step** is a single GPU forward pass that can pack **both** active decode tokens (`1` per decoding sequence without speculative decoding) and new prefill tokens together when both are present, capped by **`--max-num-batched-tokens`**. Raising that cap from `2048` (default) to `8192` on our RTX 3090 exposed three direct tradeoffs:

1. **Long prefill avoided chunking (`-45.0 ms`, `588.7 → 543.7 ms` in Sweep B):** at `2048`, chunked prefill splits a *cold* `4,203`-token prompt into three passes (`2048 + 2048 + 107`)—and in our Sweep B run (where `~1,664` tokens were prefix-cached from `w=1000`), split the `~2,539`-token uncached tail across two passes (`2048 + ~491`); at `8192`, the uncached tokens ran in a single unchunked pass.
2. **KV-cache capacity shrank by `~212 MiB` (`83,856 → 79,984` tokens, `4.48 → 4.27 GiB`):** at startup, vLLM profiles a worst-case forward pass of `max_num_batched_tokens` tokens to reserve peak temporary activation workspace, leaving `3,872` fewer tokens (`242` 16-token blocks) for KV cache.
3. **Concurrent long prefills stacked to `1,021.8 ms` p95 TTFT (Test D):** under `8192`, concurrent `~1,695`-token prompts (`requests 6..11` cold, `0..5` warm from Sweep B) stacked prefill compute up to `1,021.8 ms` p95 TTFT. Keeping the default at `2048` protects interactive decode TPOT and short prompts by letting decode steps interleave between shorter prefill chunks.

In production serving, **Automatic Prefix Caching** pays off even across thousands of distinct users because static **system prompts and tool schemas** sit at the start of every session, and stateless **multi-turn chats** and **multi-step tool-calling loops** resend the prior conversation verbatim with only the latest turn or tool output appended at the end. Three practical engineering rules follow:

- **Prompt ordering:** place static instructions, tools, and shared documents **first**, and dynamic user inputs **last**.
- **Benchmark salting:** the opposite of seeding—prepend a unique ID that varies **per run and per sweep step** when measuring *cold* latency so back-to-back runs (or sequential prompt-length steps, as in Sweep B and Test D) cannot accidentally reuse leftover KV blocks.
- **Routing and offloading:** across multiple replicas (`DP=N`), **prefix-aware / session-sticky routing** directs follow-up turns to the replica holding warm KV pages; when GPU **VRAM/HBM** fills up, modern engines can offload idle KV pages to host **CPU DRAM** (for Qwen2.5-7B, a 4,200-token KV cache is `~230 MiB`—fast enough to DMA back over PCIe in tens of milliseconds on typical servers, though exact PCIe reload latency is unmeasured on our host, compared to a `~1,023.5 ms` cold prefill).

## Interval notation

`[0,V)` means **0 is included, V is excluded**. For integer IDs and V=25, valid values are 0 through 24. `positions <= t` means positions up to and including t.

## References

- [PyTorch tensors](https://docs.pytorch.org/docs/stable/tensors.html)
- [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [PyTorch scaled_dot_product_attention (SDPA)](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [NVIDIA TensorRT accuracy considerations (FP32, TF32, FP16, BF16)](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html)
- [FlashAttention paper (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [LoRA paper (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)
- [Grouped-Query Attention paper (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)
- [vLLM / PagedAttention paper (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180)
