# Chapter 1 — Understanding Large Language Models

Notes on Chapter 1 of Sebastian Raschka's *Build a Large Language Model (From Scratch)*, covering sections 1.1 through 1.7 alongside our companion diagrams and experiments. The book follows a [three-stage roadmap](#17-building-a-large-language-model) (data & attention, pretraining a GPT-style model, and fine-tuning), and the upcoming chapters walk through every stage in code. See the [author's official companion repository](https://github.com/rasbt/LLMs-from-scratch).

!!! note "Before the chapter: the Python foundation"
    The book assumes comfort with Python before connecting it to tensors, model architecture, and training. If you want a refresher alongside this companion, [*Fluent Python*](https://www.amazon.com/dp/1492056359) and [*Data Structures and Algorithms in Python*](https://www.amazon.com/dp/1118290275) are great foundations.

## 1.1 What is an LLM?

A **large language model (LLM)** is a deep neural network (typically built on the Transformer architecture) trained on massive collections of text. The GPT-style models in this book learn by predicting the next token, which gives them broad language capabilities across many tasks. *Large* refers to both parameter count (millions to hundreds of billions of learned weights) and training corpus scale.

### What do we mean by “understanding”?

In this book, **understand** describes observable behavior: processing and generating coherent, relevant text, not human-like consciousness or subjective experience. Keeping that distinction clear helps when inspecting real outputs. In our Cosmopedia experiment, a small model quickly learned recognizable phrases while still looping on them, showing learned statistical patterns without human comprehension.

### From specialized NLP tasks to broader language capabilities

Earlier natural language processing (NLP) systems were often designed and trained for one narrow task at a time: sentiment analysis, translation, or classification. LLMs shift that breadth by supporting many language tasks through one underlying model, guided by a prompt or additional fine-tuning. NLP remains the broader field concerned with computational work on human language; LLMs are one family of approaches within it.

To place LLMs alongside earlier NLP and other neural networks, look at how the fields nest: **artificial intelligence → machine learning → deep learning**. AI covers systems performing tasks associated with intelligence. Machine learning learns patterns from data, while deep learning uses multi-layer neural networks.

<figure markdown="1">

![AI contains machine learning, which contains deep learning. Modern generative deep-learning models include generative LLMs and image or audio generators; CNN classifiers are another deep-learning example.](../assets/chapter-01/ai-map.svg)

<figcaption markdown="span">Original companion diagram based on the relationships discussed in the opening reading. It focuses on modern deep-learning examples rather than reproducing the book's figure.</figcaption>
</figure>

**Generative AI describes producing content; it is not a synonym for LLMs.** A GPT-like model generates text, while other generative models produce images or audio, and non-generative deep learning includes models like CNN classifiers. These labels describe related fields, model families, and uses rather than a single rigid taxonomy.

### Why does next-token prediction teach useful patterns?

The book's explanation connects next-word prediction with the sequential structure of language. To predict a plausible continuation, a model can benefit from learning grammar, topic, context, and relationships expressed in text. In our implementations, the prediction unit is a **token**, which may be a character, a word, or part of a word.

For example, consider this illustrative prefix:

```text
She put the ice cream in the ...
```

A plausible continuation depends on more than the immediately previous word. Earlier words constrain what makes sense. Training repeatedly rewards assigning probability to the actual continuation, which gives the model a reason to learn useful contextual patterns. The objective encourages those patterns; it does not guarantee factual correctness or human-like comprehension.

I see a connection here: we express ourselves through language, and the model learns from patterns in that expression. The sequential prediction task is simple to state, while the relationships needed to perform it well can be much richer.

Our experiments made the training signal concrete. We supplied input tokens and shifted next-token targets. Cross-entropy measured the probability assigned to the correct target; backpropagation and the optimizer updated the learned parameters. See the [character-log comparison](../preparation/training-comparison.md) and [Cosmopedia experiment](../preparation/cosmopedia.md).

### Selective attention in transformers

The attention explanation now connects with calculations we have already followed. At a position, a transformer can form a weighted mixture of information from other accessible positions. Those mixing amounts depend on the representations and learned query/key projections; value vectors supply the information being mixed.

“Selective attention” does not mean a conscious decision. It describes the calculated weighting. In our causal language model, future positions are masked, so a prediction can use its own position and earlier ones. Attention works alongside position information, feedforward networks, normalization, and residual connections.

The book focuses on transformer-based language models. We should read that as the architecture being studied, rather than a definition that every possible language model must use transformers. The original [Attention Is All You Need paper](https://arxiv.org/abs/1706.03762) introduced the Transformer architecture around attention mechanisms.

## 1.2 Applications of LLMs

A pretrained base model learns text completion; after instruction fine-tuning and post-training (as in [Chapter 7](07-finetuning-to-follow-instructions.md), where the base checkpoint continued the chef prompt while the instruction-tuned model actually performed the rewrite), the same underlying architecture follows varied prompts across very different products:

- **Conversational assistants and chatbots:** answering questions, brainstorming, tutoring, and multi-turn customer support.
- **Coding and technical workflows:** generating, explaining, reviewing, and refactoring code, or translating natural language into SQL and shell commands.
- **Reading, writing, and transformation:** summarizing long documents, extracting structured fields from messy text, rewriting tone, and translating between languages.
- **Search and retrieval-augmented Q&A:** grounding answers in private docs, codebases, or knowledge bases rather than relying on weights alone.
- **Tool-using agents:** calling calculators, APIs, databases, or shell tools in a loop to carry out multi-step tasks.

## 1.3 Stages of building and using LLMs

### Why use a specialized or locally deployed model?

A large general-purpose hosted model is not always the best fit. A smaller model adapted to a particular task can sometimes outperform a general-purpose model on that task: it does not have to be better at everything to be useful. The comparison still needs to be measured on the actual task, since specialization alone does not guarantee an improvement.

Local deployment also connects to something familiar from software engineering: if a problem can be solved on the device, we can avoid a network round trip to a remote service. That can reduce latency and remote-service costs, and is part of the appeal of edge computing.

One qualification matters: **avoiding network latency does not guarantee lower total latency.** A local device can take longer to compute a response than a powerful remote server, even after including the network trip. Queueing, model size, response length, and hardware all affect the comparison. Local deployment also shifts costs toward device capacity, energy, and maintenance rather than making computation free.

“Specialized,” “local,” and “trained from scratch” are separate choices. We can fine-tune an existing pretrained model and run it locally; we do not have to pay for pretraining from scratch to gain the benefits of local deployment. A specialized model can also run on a server.

### Pretraining and fine-tuning are different stages 🧩

The figure in this section makes an important distinction: first learn from raw text, then optionally adapt the learned model using examples of a desired task or behavior.

<figure markdown="1">

![Raw text supplies next-token targets for pretraining, producing a base model. Supervised fine-tuning continues from those weights using task inputs and desired outputs, producing an adapted model.](../assets/chapter-01/training-stages.svg)

<figcaption markdown="span">Original companion diagram of the supervised training path discussed in the reading; not a reproduction of the book's figure.</figcaption>
</figure>

During **pretraining**, the model learns to predict tokens from their preceding context. The text is often called “unlabeled” because people did not manually attach task labels to each example. But there are still training targets: the actual next tokens in the text. This is the self-supervised setup we used in our experiments.

The result is a **pretrained or base model**. At sufficient scale and with suitable training, base models can complete text and may respond to examples supplied in a prompt. That latter behavior is often called *few-shot prompting*: examples are placed in the context without updating weights. These capabilities are not guaranteed for every tiny model trained on next-token prediction. Our toy models illustrate the training mechanism; they are not broadly capable foundation models.

During **supervised fine-tuning**, we start from pretrained weights and continue training with examples chosen for a task or desired behavior. “Labeled” can mean a category label, but it can also mean a desired output sequence:

| Task | Example input | Target supplied during fine-tuning |
| --- | --- | --- |
| Classification | A customer review | A sentiment category |
| Summarization | An article | A reference summary |
| Translation | A sentence in one language | Its translation |
| Instruction following | A question or instruction | An example of an appropriate response |

These are illustrative pairings, not datasets we have prepared. A fine-tuned model is adapted toward its training tasks; fine-tuning does not automatically provide every capability in the table. For response-generation tasks, training can still use next-token prediction and cross-entropy, often focusing the loss on the desired response tokens. The data and training purpose change; the basic learning machinery need not be replaced.

Some of these abilities can already appear in a base model. Fine-tuning can make a particular behavior more reliable or better matched to a domain. This figure is one useful path, not a complete account of all later training methods.

### Instruction fine-tuning and classification fine-tuning

The book highlights two useful categories. Both adapt pretrained weights with supervised examples, but the target and expected output differ.

| Category | Example training input | Ground-truth target | Desired behavior |
| --- | --- | --- | --- |
| Instruction fine-tuning | `Translate to German: Good morning.` | `Guten Morgen.` | Generate a response that follows the instruction |
| Classification fine-tuning | An email offering an unexpected prize | `spam` | Assign a category to the input text |

An instruction example can contain an instruction, additional input text, and a desired response. The response supplies the next-token targets during training. A classification example pairs text with a label such as `spam` or `not spam`; a classifier can produce one score per category instead of next-token vocabulary scores.

These describe training approaches, not mutually exclusive capabilities. An instruction-tuned model can also be prompted to classify an email by generating a label. The distinction is how we construct the training examples and outputs. Neither kind of fine-tuning has been performed in our experiments yet. The book returns to classification in [Chapter 6](06-finetuning-for-text-classification.md) and instruction following in [Chapter 7](07-finetuning-to-follow-instructions.md).

### Where do our experiments fit?

My interpretation is right: **both experiments so far illustrated pretraining from scratch**, rather than supervised adaptation of an existing model.

- In the [character-level tiny transformer experiment](../preparation/training-comparison.md), randomly initialized weights learned from fictional log text. Each character's target was the next character. The code lives in the [character-log experiment directory](https://github.com/kantarcise/learning-llms/tree/main/experiments/character-logs).
- In the [Cosmopedia experiment](../preparation/cosmopedia.md), randomly initialized weights learned from a public sample of synthetic text using an existing tokenizer. Reusing the tokenizer did not load pretrained model weights. The [Cosmopedia experiment directory](https://github.com/kantarcise/learning-llms/tree/main/experiments/cosmopedia) contains the implementation and reports.

The fictional logs having a consistent format does not make them supervised instruction examples. Likewise, Cosmopedia being generated by another model does not make our training run fine-tuning: we used its text as next-token training material and started our weights from scratch.

We have not yet taken either trained model and adapted it with labeled task examples. A useful distinction to keep is that **more training is not automatically fine-tuning**: resuming the same pretraining objective can simply continue pretraining. Our planned resumable checkpoints concern saving training state, not changing the training stage.

## 1.4 Introducing the transformer architecture

### Encoder-decoder versus decoder-only

Textbook Transformer diagrams often group dozens of operations into two big boxes: an **encoder** and a **decoder**. The easiest way to read them is to separate the two model families:

- **Original Transformer (encoder-decoder, 2017):** built for translation with **two** stacks. The **encoder** reads the full source sentence (`"Good morning"`), and the **decoder** generates the translation (`"Guten Morgen"`) one token at a time while consulting the encoder's output through **cross-attention**.
- **GPT-style LLMs (decoder-only, what we build in this book):** drop the separate encoder and cross-attention completely. One stack of causal transformer blocks reads the prompt and continues generating new tokens in the same single stream.

If you are used to **CNN image classifiers**, read a GPT-style LLM the exact same way: instead of `image → Conv blocks → class probabilities (cat: 0.91, dog: 0.04)`, an LLM runs `tokens → Transformer blocks → vocabulary probabilities (Morgen: 0.89, Tag: 0.07)`, then appends the selected token back onto the input and repeats until a stop token.

<figure markdown="1">

![Side-by-side comparison of the original two-stream encoder-decoder Transformer for translation versus a single-stream GPT-style decoder-only LLM.](../assets/chapter-01/encoder-decoder.svg)

<figcaption markdown="span">Original companion diagram contrasting the 2017 encoder-decoder Transformer (left) with the single-stream GPT-style decoder-only architecture built in this book (right). On the left, the decoder consults the encoded English sentence through cross-attention (the purple arrow). On the right, the English sentence is already in the prompt.</figcaption>
</figure>

### The original translation model: two streams

In the original Transformer, the encoder receives the source sentence and builds context-dependent vectors using self-attention and feedforward layers. Source positions can attend across the source sentence. The decoder receives the target prefix, uses causal self-attention over that prefix, and uses **cross-attention** to consult the encoder's output. Its output scores predict the next target token. Both stacks also have residual connections and normalization. During generation, selected target tokens are fed back as the prefix grows. See [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

For an illustrative translation, the source might be `Good morning`, while the decoder starts with a start marker and then receives its generated German prefix. The two streams are different sequences. During training, shifted correct target tokens can be supplied so losses at many positions are computed together, while causal masking still hides future target positions.

The encoder's output is a **sequence of contextual vectors**, not one label or one fixed vector for the whole sentence. It is also different from the initial embedding lookup: those vectors have already been transformed by the encoder blocks. “Encoding” here does not mean merely converting text into token IDs.

Cross-attention is the new connection in that drawing: the decoder uses its current representations to query information from the encoded source. We can leave its matrix arithmetic for later. For now, distinguish it from self-attention, which mixes information within one sequence.

### What does that mean for our code?

Our models have **no separate encoder stack and no encoder–decoder cross-attention**. They take one sequence of token IDs and transform it through causal blocks:

```text
Token IDs
    ↓
Token embeddings + position embeddings
    ↓
Causal transformer blocks
    normalization → self-attention → residual addition
    normalization → feedforward   → residual addition
    ↓
Final normalization → vocabulary projection → next-token logits
```

That is the path we already traced in `TinyTransformer.forward` for the [character-log model](https://github.com/kantarcise/learning-llms/blob/main/experiments/character-logs/model.py) and `LanguageModel.forward` for the [Cosmopedia model](https://github.com/kantarcise/learning-llms/blob/main/experiments/cosmopedia/model.py). The former has one block; the latter has four. The existing experiment pages explain the [character-log run](../preparation/training-comparison.md) and [Cosmopedia run](../preparation/cosmopedia.md).

The word **decode** gets overloaded in three different ways across LLM engineering (see also [the closing calculation-path diagram](#encoder-and-decoder-useful-names-incomplete-explanations)):

| Usage | What it actually means |
| --- | --- |
| **Decoder-only architecture** (this chapter) | The GPT-style causal block stack that generates tokens left-to-right without a separate encoder or cross-attention. |
| **Decode phase** (inference serving) | Generating output tokens `2..N` one token at a time after prefill finishes (measured by TPOT). |
| **`tokenizer.decode(ids)`** (tokenization) | Converts integer token IDs back into readable text (joining token pieces and UTF-8 bytes). |

For now, trace how each model uses “Good morning” after generating “Guten”; [Chapter 3](03-coding-attention-mechanisms.md) explains the attention calculation.

### BERT-like versus GPT-like models

Two major model families grew out of the original 2017 Transformer: **BERT** (*Bidirectional Encoder Representations from Transformers*) uses an encoder stack in which each position can read both sides, while **GPT** (*Generative Pretrained Transformer*) uses a causal stack in which each position can read the sequence so far. Because the English prompt and the German reply share that single sequence, GPT needs no separate cross-attention step.

A useful starting picture is “BERT fills masked tokens using both sides; GPT continues a prefix left-to-right.” These describe typical **pretraining objectives**, not a requirement that every later use contain a mask or an unfinished sentence.

| Question | BERT-like encoder model | GPT-like causal model |
| --- | --- | --- |
| Which context can a position use? | Both earlier and later visible input positions | Its own position and earlier positions |
| Typical pretraining exercise | Recover selected hidden/corrupted tokens | Predict the next token at each position |
| Illustrative input | `The cat sat on the [MASK].` | `The cat sat on the` |
| Illustrative target | `mat`, using context on either side where available | The next token, such as ` mat` |
| Our experiments? | No | Yes, simplified versions |

BERT's masked-language modeling trains representations using context on both sides; its original training also used another objective. Not every selected token is literally replaced by `[MASK]`. During downstream classification, an encoder can receive an ordinary unmasked input. See the [BERT paper](https://arxiv.org/abs/1810.04805).

For GPT-style training, we can supply a complete text window and calculate next-token loss at many positions in parallel. The **causal attention mask** makes each position behave as though only its prefix is visible. This connects directly to our shifted [`job=orde` / `ob=order` walkthrough](../preparation/first-conversation.md#eight-next-token-tasks-and-one-weight-update) from the [character-log experiment](../preparation/training-comparison.md). At generation time, we extend the available prefix one token at a time; the initial prefix can itself be a complete sentence or instruction.

I wondered whether BERT-like models are useful anymore. Encoder models still have roles in classification, retrieval, and representation learning. For example, the authors of [ModernBERT](https://huggingface.co/blog/modernbert) describe a newer encoder family evaluated on classification and retrieval tasks. That is a reason to keep the architecture distinction, rather than treating encoder models as an obsolete step toward chat models. We do not need a separate encoder experiment to continue this chapter.

### Zero-shot and few-shot: examples in the prompt

These terms describe how many demonstrations of the requested task are included in the prompt. In the setting discussed here, **the model's weights remain fixed**. “Few-shot learning” is also called *in-context learning* in this usage; it is different from fine-tuning with backpropagation. The [GPT-3 paper](https://arxiv.org/abs/2005.14165) evaluates zero-, one-, and few-shot settings without gradient updates for these prompt demonstrations.

<figure markdown="1">

![Zero-shot translation supplies an instruction and query without demonstrations; few-shot translation adds example input-output pairs before the query. Neither prompt changes model weights.](../assets/chapter-01/zero-few-shot.svg)

<figcaption markdown="span">Illustrative prompts and expected answers, not outputs measured from our toy models.</figcaption>
</figure>

**Zero-shot does not prove the task was absent from pretraining.** It means we supplied no demonstrations in this prompt. A model may already have encountered translation data or related tasks during training. A few-shot prompt adds examples that help indicate the pattern, format, or intended meaning; it does not create an optimizer update.

This helps separate three ideas:

- **Pretraining:** update weights from a broad text-prediction objective.
- **Fine-tuning:** update pretrained weights using additional training examples for an adaptation goal.
- **Zero-/few-shot prompting:** use existing weights, with zero or a few demonstrations in the input context.

In practice, few-shot prompting is useful when you want to steer output format, tone, or edge-case rules immediately without training or deploying a separate checkpoint: think of showing a contractor three sample outputs before they start. The serving tradeoff is that those examples consume prompt tokens on every request (though [Automatic Prefix Caching](../preparation/glossary.md#pagedattention-and-automatic-prefix-caching) can amortize them when placed at the front of the prompt), whereas fine-tuning bakes the behavior into the weights.

### Transformer is an architecture, not a synonym for LLM

Not every Transformer is a language model. A **Transformer** is a general neural-network architecture for processing sequences of vectors: feed it image patches and you get a Vision Transformer ([ViT](https://arxiv.org/abs/2010.11929)), feed it audio frames and you get speech models, or feed it biological sequences for protein folding.

An **LLM** is what you get when you apply that architecture (typically a GPT-style decoder-only Transformer) to text tokens at large scale. In this book we focus on GPT-style LLMs, but “Transformer” and “LLM” are not interchangeable terms.

## 1.5 Utilizing large datasets

### Corpus size is not the same as the training budget

A **corpus** is a collection of text gathered for study or training (plural: **corpora**). Our six fictional log sequences form a tiny corpus; Cosmopedia and Dolma are much larger examples (see [Corpus in the glossary](../preparation/glossary.md#corpus)).

Looking at GPT-3's pretraining sources raises a natural question: if the available sources totaled **499 billion** tokens, why did training process **300 billion**?

| GPT-3 source | Available tokens |
| --- | ---: |
| Filtered Common Crawl | 410 billion |
| WebText2 | 19 billion |
| Books1 | 12 billion |
| Books2 | 55 billion |
| Wikipedia | 3 billion |
| **Total** | **499 billion** |

The answer is **unequal sampling** ([GPT-3 paper, §2.2](https://arxiv.org/html/2005.14165v4#S2.SS2)): training budgets are constrained by compute, not just disk size. Higher-quality sources (like Wikipedia and Books1) were sampled multiple times, while Filtered Common Crawl and Books2 received less than a single full pass. So 300 billion tokens processed does not mean 300 billion distinct tokens read once, and later [Chinchilla scaling-law research](https://arxiv.org/abs/2203.15556) revisited how to balance model size against training-token count.

The same rule shows up on a smaller scale in our [Cosmopedia run](../preparation/cosmopedia.md): available text on disk and total tokens processed during training are separate numbers, especially when batches repeat across epochs.

### Open-data scale: Dolma

GPT-3's training corpus was never released publicly, so open-weight LLMs rely on public corpora such as AI2's [Dolma](https://huggingface.co/datasets/allenai/dolma) (released under ODC-BY with [open-source processing tools](https://github.com/allenai/dolma)). The dataset card lists these **gzip-compressed** download sizes:

| Release | Compressed size | Context |
| --- | ---: | --- |
| v1.5 | 6.4 TB | Roughly 3 trillion tokens |
| v1.6 | 5.4 TB | Updated corpus |
| v1.7 | 4.5 TB | Default release when checked |
| v1.6 sample | 16.4 GB | Roughly 10 billion tokens |

Source: [official Dolma version table](https://huggingface.co/datasets/allenai/dolma#versions) (checked October 2026). These are compressed download sizes, not decompressed or tokenized storage requirements.

### The encouraging part: reuse pretrained weights

Multi-terabyte corpora like Dolma show why pretraining from scratch is so expensive, which brings us to §1.5's practical takeaway: we do not need to repeat enormous pretraining runs for every application. Available pretrained models can be adapted to particular tasks using much smaller task-specific datasets (as we do with GPT-2 Small in Chapter 6 and GPT-2 Medium in Chapter 7).

That differs from our preparation runs (character-logs and Cosmopedia), where we initialized weights randomly from scratch to expose how the pretraining mechanism works rather than to match the scale of the tables above.

## 1.6 A closer look at the GPT architecture

### Self-supervised learning: the text supplies its own targets

The phrase **self-supervised learning** connects to something that surprised me during preparation. In my supervised CNN/object-detection work, someone had to provide labels or bounding boxes. For next-token pretraining, the text already contains the answer at the next position.

```text
Input positions:   j o b = o r d e
Target positions:  o b = o r d e r
```

There are still targets and a loss. We construct them by shifting the text, rather than manually labeling each prediction. That is the self-labeling idea here; the model is not inventing its own ground truth. Text collection, cleaning, and filtering still require work. CNNs can also be trained with self-supervised objectives, so the distinction is the training setup rather than images versus text.

Our [shifted-target walkthrough](../preparation/first-conversation.md#eight-next-token-tasks-and-one-weight-update) explains those eight prediction tasks; the [training comparison](../preparation/training-comparison.md) records the subsequent runs.

!!! note "Four learning paradigms at a glance"
    - **Supervised learning:** humans supply explicit labels or bounding boxes (image classification, spam detection, or instruction fine-tuning).
    - **Self-supervised learning:** targets are constructed automatically from the raw data itself (next-token prediction in GPT, masked tokens in BERT).
    - **Unsupervised learning:** finds structure or clusters in data without target labels (e.g., k-means clustering, PCA).
    - **Reinforcement learning:** learns a policy from reward or preference signals through interaction (used in later LLM post-training stages).

### Autoregressive generation: predict, append, repeat

Yes, **token** is the more precise unit than word. Our first model generated characters. The Cosmopedia tokenizer can represent word fragments, whole words, and punctuation. A word-by-word illustration is helpful as long as we do not assume those are the actual token boundaries.

An **[autoregressive](../preparation/glossary.md#autoregressive-generation)** language model predicts the next token conditioned on the available preceding tokens. At generation time, a selected output token is appended to that context and becomes input for the next prediction.

<figure markdown="1">

![Three illustrative next-token predictions grow This into This is an example. At each step the same model predicts a next token, which is appended to the context; weights remain unchanged.](../assets/chapter-01/autoregressive-loop.svg)

<figcaption markdown="span">Original companion illustration of the sequence described during reading. It assumes each displayed word addition is one token for clarity; actual token boundaries depend on the tokenizer. These are illustrative outputs, not results from our models.</figcaption>
</figure>

Each row uses the **same model and weights**. We perform another forward pass to calculate scores, select the next token, and extend the input. There is no `backward()` or optimizer update in this generation loop. At each causal attention position, only that position and its predecessors are accessible.

Generation is sequential across newly produced tokens. Pretraining is different: correct tokens from the dataset supply the shifted targets and prefixes, so many positions can be trained together with a causal mask. We do not have to generate a sentence token by token to calculate its training loss.

### The GPT decoder-only dataflow

The book describes GPT as decoder-style rather than an encoder-decoder translation model. As discussed in [1.4](#14-introducing-the-transformer-architecture), that means our models do not need a separate encoder or encoder-decoder cross-attention. “Decoder-only” is not the original decoder copied unchanged.

The familiar path remains:

```text
Token IDs → embeddings + positions → causal transformer blocks
          → final normalization → vocabulary scores → next token
```

In our preparation experiments, we built small GPT-like architectures and pretrained them from scratch using this exact pipeline. The [character-log model](https://github.com/kantarcise/learning-llms/blob/main/experiments/character-logs/model.py) has one block; the [Cosmopedia model](https://github.com/kantarcise/learning-llms/blob/main/experiments/cosmopedia/model.py) has four blocks and multiple attention heads. Both connect the book's concepts to runnable code while illustrating shared foundations rather than the scale of larger GPT models.

“Relatively simple” is a comparison of architectural structure. It does not mean training a capable language model is easy, or that every later model uses exactly the same design. The next-token objective and the block structure give us a useful foundation to recognize as the book develops them.

### Emergent behavior: capabilities beyond the explicit training task

In systems and science, **emergent** describes a higher-level property that appears when simple rules operate at scale, even though it was never programmed directly (like a traffic jam emerging from individual cars braking). In LLMs, **emergent behavior** describes the ability to perform tasks the model was not explicitly trained for: next-token prediction is the only explicit pretraining objective, yet a large enough model can use those learned patterns to answer questions, summarize, or translate prompted text.

This does not establish that the training corpus contained no related examples, nor does the term imply consciousness. It also does not mean every small next-token model acquires these abilities: our experiments learned patterns, but their generated text did not demonstrate broad task competence.

## 1.7 Building a large language model

The author's three stages provide a map for the implementation work ahead. Section 1.3 described the model-development process; this section explains how the book will teach us to build it.

<figure markdown="1">

[![Sebastian Raschka's roadmap: data preparation, attention, and architecture lead to pretraining a foundation model, followed by classification or instruction fine-tuning.](https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg)](https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg)

<figcaption markdown="span">The book's three-stage roadmap, by [Sebastian Raschka](https://sebastianraschka.com/llms-from-scratch/), embedded from his website. Open the image for the full-size view. This is the author's figure, not an original companion illustration.</figcaption>
</figure>


| Stage | What we will work on | Connection to our preparation |
| --- | --- | --- |
| 1. Data preparation and architectural foundations | Prepare text inputs and implement attention; see [Chapter 2](02-working-with-text-data.md) and [Chapter 3](03-coding-attention-mechanisms.md). | We traced characters to IDs and embeddings, then worked through queries, keys, values, and causal masking. |
| 2. Implement and pretrain a GPT-like model | Assemble the model, train on a small educational dataset, and evaluate it; see [Chapter 4](04-implementing-a-gpt-model.md) and [Chapter 5](05-pretraining-on-unlabeled-data.md). | Our tiny models, training loops, loss plots, and validation comparison introduced this cycle. |
| 3. Fine-tune a pretrained model | Adapt existing pretrained weights for [classification](06-finetuning-for-text-classification.md) or [instruction following](07-finetuning-to-follow-instructions.md). | This is still ahead of us. Neither preparation experiment performed fine-tuning. |

Fine-tuning is a common next stage, not a requirement for every language model. A pretrained base model is already a model and can generate text. Classification and instruction following are different adaptation paths, rather than mandatory steps that every model must undergo in sequence.

!!! tip "Why follow a book when you can just ask an AI?"
    A book supplies an ordered sequence, a stable reference, and a coherent end-to-end implementation. Conversations with an AI help unpack dense lines, connect concepts to prior engineering experience, and test your understanding. Recognizing a diagram is not the same as implementing and explaining it from scratch: the upcoming chapters build those details in a deliberate order.

## Questions to carry forward

- How should we distinguish useful language competence from human-like “understanding”?
- How does simple next-token prediction give rise to the broader abilities demonstrated by larger models?
- Where does the philosophical question of consciousness sit relative to observable model behavior?

## End of chapter

### Key takeaways

- Modern LLMs extend beyond single-task NLP pipelines. Earlier NLP included rule-based, statistical, and neural approaches; the history is broader than a single replacement of rules by LLMs.
- Next-token pretraining is self-supervised: the text supplies its own shifted targets. Fine-tuning can then adapt a pretrained model to a classification task or instruction format.
- GPT-style models generate [autoregressively](../preparation/glossary.md#autoregressive-generation): predict a token, append it, and use the extended context for the next prediction.
- The Transformer family includes encoder-only (BERT-style), decoder-only (GPT-style), and encoder-decoder designs. This book focuses on building a GPT-style decoder-only model.

### Encoder and decoder: useful names, incomplete explanations

Saying “an encoder parses text and a decoder generates text” tells you less than the actual tensor operations inside a block, and the words themselves are overloaded (as summarized in [§1.4](#what-does-that-mean-for-our-code)). Both levels have a purpose: **encoder and decoder** describe high-level roles and information flow, while the calculation path below shows what a GPT-style block actually executes:

```text
Token IDs
   │
   ▼
Look up token vectors + position vectors
   │
   ▼
┌─ Our pre-normalization transformer block ───────────┐
│                                                    │
│  x ──► normalization ──► causal attention ──► a      │
│  │                         + output projection     │
│  └──────────────────────► y = x + a                │
│                                                    │
│  y ──► normalization ──► linear expansion          │
│  │                          │                      │
│  │                          ▼                      │
│  │                         GELU                    │
│  │                          │                      │
│  │                          ▼                      │
│  │                     linear contraction ──► f    │
│  └──────────────────────► z = y + f                │
│                                                    │
└────────────────────────────────────────────────────┘
   │
   ▼
Further blocks, if the model has them
   │
   ▼
Final normalization → vocabulary projection → logits
```

Here `x`, `y`, and `z` are representations at successive points in the block; `a` and `f` are the attention and feedforward updates. Both additions preserve the vector width. During generation we select a next token from the final position's logits; during training we compare logits at the supervised positions with their target IDs.

This is the design used in our experiments, not a requirement that every Transformer use learned position embeddings, this normalization placement, or GELU. The high-level names help compare architectures; the calculation view helps us understand their implementation.

Next: [Chapter 2 — Working with Text Data](02-working-with-text-data.md).
