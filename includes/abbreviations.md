*[TTFT]: Time To First Token — wait from request submission until the first output token arrives (driven by queue wait + prefill).
*[TPOT]: Time Per Output Token — average latency between consecutive streamed tokens during autoregressive decode.
*[KV cache]: Cached Key and Value vectors from earlier tokens at each layer, reused during decoding to avoid recomputing past positions.
*[GQA]: Grouped-Query Attention — shares fewer Key/Value heads across groups of Query heads (e.g., 4 KV heads for 28 Q heads in Qwen2.5-7B), shrinking KV cache size.
*[MHA]: Multi-Head Attention — classic attention where every Query head has its own Key and Value head.
*[LoRA]: Low-Rank Adaptation — freezes pretrained weights and trains a small low-rank side branch in parallel, avoiding gradients and optimizer states on the frozen base model.
*[SDPA]: Scaled Dot-Product Attention — PyTorch's built-in attention API that dispatches to fused kernels (such as FlashAttention-2) when device, dtype, and mask preconditions match.
*[BF16]: Brain Floating Point (16-bit) — 1 sign, 8 exponent (same range as FP32), 7 mantissa bits; halves weight storage relative to FP32.
*[FP16]: IEEE 754 Half-Precision Floating Point (16-bit) — 1 sign, 5 exponent (max 65,504), 10 mantissa bits.
*[FP32]: IEEE 754 Single-Precision Floating Point (32-bit) — 1 sign, 8 exponent, 23 mantissa bits (4 bytes per number).
*[TF32]: TensorFloat-32 — NVIDIA Ampere+ Tensor Core compute mode keeping FP32 storage in memory while rounding mantissa to 10 bits during matmul.
*[PagedAttention]: vLLM's OS-style virtual memory for KV cache: fixed-size physical blocks (pages) mapped by per-request page tables to eliminate external fragmentation, minimize internal waste, and enable prefix sharing.
*[FlashAttention]: IO-aware exact attention algorithm that tiles Q, K, and V in fast on-chip SRAM to avoid materializing the O(T²) attention matrix in GPU VRAM.
*[LayerNorm]: Layer Normalization — normalizes each token vector's coordinates using its mean and variance, then applies learned scale and shift.
*[GELU]: Gaussian Error Linear Unit — smooth nonlinear activation function used inside GPT feedforward blocks.
*[VRAM]: Video RAM — dedicated high-bandwidth GPU memory (GDDR6X on RTX 3090; HBM on datacenter GPUs).
*[HBM]: High Bandwidth Memory — stacked memory used on datacenter GPUs (A100/H100/MI300X) and TPUs.
*[OOM]: Out Of Memory — allocation failure when tensors exceed available GPU VRAM or host RAM.
*[MoE]: Mixture of Experts — architecture routing each token through a learned subset of feedforward expert networks.
*[DPO]: Direct Preference Optimization — preference fine-tuning method that trains directly on chosen vs. rejected response pairs.
*[SFT]: Supervised Fine-Tuning — fine-tuning a pretrained LLM on labeled or worked instruction–response examples.
*[BPE]: Byte-Pair Encoding — subword tokenization algorithm that iteratively merges frequent symbol pairs (used by GPT-2 and modern LLMs).
*[BERT]: Bidirectional Encoder Representations from Transformers: encoder-only Transformer family pretrained with masked language modeling using both left and right context.
*[GPT]: Generative Pretrained Transformer: decoder-only Transformer family pretrained to predict the next token left-to-right using causal self-attention.
*[LLM]: Large Language Model: deep neural network (typically a Transformer) trained on large text corpora to process and generate language.
*[NLP]: Natural Language Processing: computational field focused on analyzing, understanding, and generating human language.
*[RAG]: Retrieval-Augmented Generation: retrieving relevant external passages and placing them in the prompt so an LLM can ground its answer without weight updates.
*[CNN]: Convolutional Neural Network: neural architecture using learned spatial filters, widely used for image classification and object detection.
*[RNN]: Recurrent Neural Network: sequence architecture that processes tokens one step at a time, updating a fixed-width hidden state carried from earlier steps.
*[LSTM]: Long Short-Term Memory: gated RNN variant that adds a dedicated cell state to retain longer-range sequence information more reliably.
*[MLP]: Multilayer Perceptron (feedforward network): stacked linear layers with nonlinear activations; in our GPT-2 block, it expands each token vector, applies GELU, and projects it back to the original width.
*[ViT]: Vision Transformer: Transformer architecture applied to sequences of image patches instead of text tokens.
*[AdamW]: Adam with decoupled Weight Decay: adaptive optimizer that tracks per-parameter first and second gradient moments alongside separate weight decay.
*[UTF-8]: Variable-width character encoding (1 to 4 bytes per character) that represents every Unicode code point and is backward-compatible with ASCII.
*[Unicode]: Universal character standard assigning a unique code point to characters, symbols, and emoji across writing systems.
*[logits]: Raw, unnormalized prediction scores (such as next-token or class scores) before softmax converts them into probabilities.
*[softmax]: Function turning raw scores into nonnegative weights or probabilities summing to 1: p_i = exp(z_i) / sum(exp(z)) (masked -infinity scores become 0).
*[backpropagation]: Reverse-mode automatic differentiation algorithm that computes how the loss changes with respect to every trainable parameter (gradients).
*[cross-entropy]: Loss function equal to -ln(p_correct) for classification or next-token prediction: penalizes low probability assigned to the true target.
*[causal mask]: Upper-triangular -infinity attention mask blocking future positions so token t can attend only to positions 0..t.
*[autoregressive]: Generating a sequence one token at a time, feeding each newly chosen token back into the context for the next prediction.
*[MPS]: Metal Performance Shaders — PyTorch's GPU acceleration backend on Apple Silicon Macs.
*[SSE]: Server-Sent Events — HTTP streaming protocol used by OpenAI-compatible /v1/chat/completions endpoints to stream tokens incrementally.
