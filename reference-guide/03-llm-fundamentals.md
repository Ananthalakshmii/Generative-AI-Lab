# Large Language Models Explained

*From Transformer to ChatGPT, and the Model Landscape*

## Where this fits in your GenAI journey

Chapter 2 gave you the Transformer architecture itself — attention, encoders, decoders, the machinery. This chapter answers the next question: how does that machinery turn into something you can actually type a question into and get a useful answer back? You'll trace the path from a raw, decoder-only Transformer to a product like ChatGPT, and then survey the real, current landscape of models and providers — the same ones on your resume (Azure OpenAI/GPT-4, Hugging Face, Ollama, Groq) — so that when you build with them starting in Chapter 6, you understand *what* you're choosing between and *why*.

## 1. Pretraining, in plain English

Strip away the hype, and a large language model starts life doing something almost embarrassingly simple: **predict the next token, given everything before it.**

A token is roughly a chunk of text (we'll define it precisely in the next section). Feed the model a sentence with the last token hidden — "The capital of France is ___" — and its entire job during training is to guess what comes next. It makes a guess, compares it to the real next token, gets penalized for being wrong, and adjusts its internal parameters (weights) very slightly to do better next time. Repeat this not thousands, not millions, but **trillions** of times, over a training set scraped from a huge fraction of the public internet, books, code repositories, and more — and you have "pretraining."

This is the decoder-only Transformer from Chapter 2 in its native habitat: it reads a sequence left-to-right and, at each position, produces a probability distribution over "what token comes next." Nothing in that objective mentions facts, reasoning, code syntax, or politeness. So why does a model trained on such a narrow, mechanical task end up able to write working Python, explain the causes of a historical event, or follow a chain of logical steps?

The honest answer: **next-token prediction at massive scale is a brutally demanding task, and the only way to get good at it is to implicitly absorb an enormous amount of structure about the world.** Consider what it actually takes to reliably predict the next word in:

- "def fibonacci(n):\n    if n <= 1:\n        return ___" — you must have absorbed the *syntax and semantics of Python*, not just its vocabulary.
- "The treaty ended the war in ___" — you must have absorbed *historical facts*.
- "If all A are B, and all B are C, then all A are ___" — you must have absorbed a *pattern of logical inference*.

A model that only memorized surface statistics (which word tends to follow which) would do badly on billions of such predictions, because the "correct" next token depends on grammar, facts, causality, and multi-step reasoning threaded through the preceding context. To minimize its prediction error across a training set that large and that diverse, the model is forced — purely by the pressure of the optimization objective — to build internal representations that capture grammar, world knowledge, and reasoning patterns, because there is no cheaper way to get the next-token predictions right that often. Capability emerges as a side effect of a simple objective pursued at an extreme scale. This is the single most important idea to internalize about how today's LLMs work: nobody hand-coded "reasoning" or "facts about France" into the model; both are *compressed byproducts* of the next-token-prediction objective applied to enough data.

The result of pretraining is a **base model** (also called a raw or foundation model). As you'll see in Section 4, a base model is a powerful but raw text-completion engine — not yet the polite, instruction-following assistant you're used to.

## 2. Tokenization in practice: Byte-Pair Encoding (BPE) and subword tokenization

Before a Transformer can predict "the next token," text has to be chopped into tokens in the first place. The choice of how to do that chopping has real, practical consequences for cost and model behavior, so it's worth understanding rather than treating as a black box.

**Why not whole words?** The obvious approach is to give every English word its own ID — "cat" is token 104, "dog" is token 892, and so on. This fails fast:

- The vocabulary would need to be enormous to cover every word in every language, plus names, plus technical jargon, plus slang — and it would still never be complete.
- Typos ("teh"), rare words, brand-new words (think of a slang term that didn't exist two years ago), and words in languages the vocabulary wasn't built for would all be unrepresentable. The model would have no way to even *see* them as input.

**Why not individual characters?** The opposite extreme — split everything into single letters ("c", "a", "t") — solves the coverage problem (any string of Unicode characters can be represented) but creates a new one: sequences become very long. A short paragraph that is a few hundred words becomes a few thousand character-tokens, and since Transformer compute scales with sequence length, this is expensive and makes it harder for the model to track long-range relationships across what is now a much longer sequence.

**The middle ground: subword tokenization via Byte-Pair Encoding (BPE).** BPE (and close relatives like WordPiece and SentencePiece's unigram model) learns, from statistics over a large text corpus, which chunks of characters occur together often enough to deserve their own token. The algorithm starts with individual characters and repeatedly merges the most frequent adjacent pair into a new token, building up a vocabulary of common sub-word chunks — common whole words end up as single tokens, while rarer or more complex words get split into a handful of meaningful fragments.

A concrete example: the word **"unbelievable"** might be tokenized not as one token, and not as thirteen individual letters, but as something like:

```
"un" + "believ" + "able"
```

(The exact split depends on the specific tokenizer and vocabulary a given model uses, but the pattern — common prefixes, roots, and suffixes becoming their own tokens — is consistent across BPE-style tokenizers.) This gives the model the best of both worlds: frequent language is encoded efficiently in few tokens, while a word it has never seen before can still be represented by decomposing it into familiar pieces, so coverage is effectively unlimited without an unbounded vocabulary.

**Why this matters practically:** this is exactly why token counts don't map 1:1 to word counts, and why that discrepancy matters to you as an engineer. API pricing (for GPT-4, Claude, Gemini, and others) is billed per token, not per word, and context window limits (Section 3) are also measured in tokens. A rough rule of thumb for English text is about 1 token ≈ 0.75 words, but this varies by language, by how "common" the vocabulary in the text is, and by the specific tokenizer a model uses — code, non-English text, and rare technical terms typically tokenize *less* efficiently (more tokens per word) than everyday English prose. When you estimate cost or check whether a document fits in a context window, always think in tokens, not words — and when in doubt, use the model provider's own tokenizer/token-counting tool rather than guessing.

## 3. Context window, explained plainly

The **context window** is the maximum number of tokens a model can "see" at once — and critically, this is **input and output combined**. If a model has a 128K-token context window and you send it a 100K-token document, it only has 28K tokens of "room" left for its own response (and for any system instructions, conversation history, etc., that also count against the same budget).

Why does this matter so much in practice? Because it is the direct, practical reason Retrieval-Augmented Generation (RAG — covered in depth in Chapter 12) exists at all. You cannot simply paste your entire company's internal documentation, codebase, or knowledge base into a prompt every time you have a question — it would not fit in any context window, and even where it technically would fit, doing so for every query would be enormously wasteful and slow. RAG exists precisely to work around the finite-context problem: retrieve only the small number of relevant chunks of text for a given query, and feed *those* into the context window instead of everything.

**Context windows have grown dramatically.** Early GPT-3/GPT-3.5-era models topped out around 4,000 tokens (roughly 3,000 words — a few pages). Models available today commonly offer 128K tokens, and some frontier and open models now advertise context windows in the 1-million-token range (and beyond) — enough to fit an entire codebase or a short novel in a single prompt.

**But a bigger context window is not a free lunch.** Two honest trade-offs are worth remembering before you reach for "just use a huge context window" as your default architecture:

- **Cost scales with tokens processed.** A 500K-token prompt costs roughly 500K tokens' worth of money every single time you send it, even if 95% of it is boilerplate the model has "seen" before (prompt caching, covered later in this guide, helps here but doesn't eliminate the cost entirely).
- **"Lost in the middle."** Empirically, models tend to pay less attention to information buried in the *middle* of a very long context than to information near the beginning or the end. This means stuffing a huge amount of text into the context window doesn't guarantee the model will actually use the important parts effectively — recall for a single fact in the middle of 200K tokens is often worse than recall for the same fact in the middle of 10K tokens. This is a direct, practical consequence of how attention (Chapter 2) distributes its focus across a sequence: more tokens to attend over means attention is, in effect, spread thinner.

The practical takeaway: a large context window is a useful tool, but it is not a substitute for good retrieval and prompt engineering — it raises the ceiling on what's *possible*, not a guarantee of what's *effective*.

## 4. From a raw pretrained model to an assistant: instruction tuning and alignment

Here's a fact that surprises a lot of newcomers: **a raw pretrained model does not reliably answer questions.** Remember, its only training objective was "predict a plausible continuation of this text." So if you hand a base model the prompt "What is the capital of France?", it has no built-in notion that it is supposed to *answer* — it might just as plausibly continue with more questions ("What is the capital of Germany? What is the capital of Spain?"), because that is a statistically plausible continuation of a text that looks like a list of quiz questions. The base model is completing a pattern, not fulfilling an intent.

Turning that raw completion engine into something that behaves like "ChatGPT" — reliably following instructions, answering directly, refusing harmful requests — requires an additional training stage on top of pretraining. At a high level, this generally has two parts (full technical depth is in Chapter 14, Fine-Tuning & PEFT — this is intentionally just the concept):

1. **Supervised Fine-Tuning (SFT) on instruction/question-answer data.** The model is further trained on a curated dataset of example prompts paired with the kind of response a helpful assistant *should* give — "Question → good answer," "Instruction → correct execution," over and over. This teaches the model the *behavior pattern* of being an assistant: respond directly to the user's request, in the user's expected format, rather than treating the prompt as a text sample to continue.
2. **Reinforcement Learning from Human Feedback (RLHF)**, and related techniques. Human raters compare multiple candidate responses from the model and rank them by quality, helpfulness, and safety. That ranking data is used to further train the model (often via a reward model that learns to score responses the way humans did) to prefer the kinds of responses humans rated highly — including refusing requests that are harmful, deceptive, or against the provider's usage policies.

This is the real, practical reason "GPT" and "ChatGPT" are different things, even when GPT is the underlying model: the raw pretrained model (sometimes made available separately, e.g., as a "base model" on Hugging Face) is a powerful but unpredictable text-completion engine, while the instruction-tuned, RLHF'd version is a product that has been shaped, through a second training stage, to behave like a cooperative assistant. The same distinction applies across providers — Anthropic's Claude, Meta's Llama, and others all go through an analogous alignment process on top of their respective pretrained base models, even though the specific techniques and names for each stage differ.

## 5. Scaling laws, briefly and honestly

Through the late 2010s and into the 2020s, researchers observed a strikingly consistent empirical pattern: **a model's performance (measured as prediction loss on held-out text) improves in a smooth, predictable way as you scale up parameters (model size), data (training tokens), and compute (how long/how much hardware you train for) together.** This is the core idea behind what the field calls "scaling laws" — notably studied in work like OpenAI's early scaling-law papers and DeepMind's "Chinchilla" paper, which refined the finding that these three factors need to be scaled *together* in the right proportion, not just by throwing more of any single one at the problem.

This observation — that you could predict, in advance, roughly how much better a model would get if you scaled it up — is a major reason the industry raced toward ever-larger models for several years: scaling was a comparatively reliable lever for better capability, and it was easier to invest in "more of the same" than to find fundamentally new architectures or training methods.

**But bigger is not always better for a given job, and the more recent trend pushes back on "just scale up."** There is now a strong, parallel trend toward smaller, more efficient models trained on more carefully curated (rather than just larger) data, which can match or exceed the performance of older, much larger models on many practical tasks at a fraction of the compute and cost. This is precisely the category of model you'll run locally via Ollama in Chapter 6 — a 7-billion- or 8-billion-parameter open-weight model, well-curated, can be perfectly capable for many real tasks (summarization, structured extraction, simple Q&A) while running on a laptop, something a 500-billion-parameter frontier model obviously cannot do. The lesson for an engineer choosing a model isn't "always pick the biggest" — it's "match the model's scale to the task's actual difficulty and your cost/latency budget," a theme that returns directly in Section 8.

## 6. The model landscape: real names, honest categories

This space moves fast, and any claim that a specific model is "the best" will likely be stale within months. What's durable is the set of **categories** these models fall into and the trade-offs that come with each category — so that's how this section is organized.

### (a) Closed/proprietary API models

These are models you access only through an API call — you send text, you get text back, but you never see the model's weights (its actual learned parameters) and cannot run it yourself.

- **OpenAI — GPT-4 family.** Accessed via OpenAI's own API, or via **Azure OpenAI**, which is Microsoft's enterprise-hosted version of the *same* underlying OpenAI models. The important thing to understand is what Azure OpenAI actually adds on top of the model itself: enterprise compliance certifications (relevant if you've worked with regulated data, as your background in compliance platforms has), private networking (so API traffic can stay inside a customer's Azure virtual network rather than traversing the public internet), formal SLAs (service-level agreements on uptime/latency), and integration with the rest of the Azure ecosystem (identity, logging, billing). The model's capabilities are the same GPT-4-family model either way — Azure OpenAI is an enterprise *delivery wrapper*, not a different model.
- **Anthropic — Claude family.** Accessed via Anthropic's API (or via cloud marketplaces like AWS Bedrock and Google Cloud Vertex AI).
- **Google — Gemini family.** Accessed via Google's AI Studio/Vertex AI.

### (b) Open-weight models

**"Open-weight"** means the trained model's parameters (weights) are published for anyone to download and run — on your own hardware, in your own cloud account, with no API call to a third party required. This is distinct from **fully open-source**, which would also require the training *data* and training *code* to be public — a much rarer and stricter standard that most "open" models do not actually meet (you can run the model, but you typically can't fully reproduce how it was built).

- **Meta — Llama family.** Widely used, broadly capable, available in multiple sizes.
- **Mistral** — a French AI company producing efficient open-weight models, often competitive at smaller sizes.
- Others worth knowing by name as you go deeper: Qwen (Alibaba), Gemma (Google's open-weight sibling to Gemini), DeepSeek, and Microsoft's Phi family of small models.

### (c) Inference providers for open models

Having an open-weight model's files doesn't mean you have anywhere fast or convenient to run it — this is the gap inference providers fill: they host open-weight models for you, and you call them over an API, much like a closed model, except you're choosing *which* open model to run.

- **Groq** is distinctive specifically for *hardware*, not for training its own frontier models. Groq builds custom chips called **LPUs (Language Processing Units)**, purpose-built for extremely fast token generation during *inference* (running a model to get an answer) — not for training. The practical effect, which you'll feel directly when you use it in Chapter 6, is dramatically lower response latency and higher tokens-per-second throughput for open-weight models like Llama, compared to running the same model on general-purpose GPU hardware. Groq doesn't train the models it serves; it serves other companies' open-weight models exceptionally fast.
- **Hugging Face Inference API / Inference Endpoints** — Hugging Face is both the de facto hub where open-weight models are published and downloaded, and a provider of hosted inference so you can call a model via API without downloading and running it yourself. This is useful for prototyping against a huge range of open models without managing any infrastructure.

### (d) Fully local serving

- **Ollama** packages open-weight models (Llama, Mistral, Gemma, and many others) with sensible default configurations — quantization settings, prompt templates, memory management — so that you can download and run a capable model on your own laptop or server with essentially one command (`ollama run llama3`, for example). No API key, no per-token billing, no data leaving your machine. You'll use this hands-on in Chapter 6; the trade-off is that you're bounded by your own hardware's memory and compute, so you'll typically run smaller models (the kind discussed in Section 5's "smaller, efficient" trend) rather than frontier-scale ones.

## 7. Open vs. closed: the real trade-offs

Four dimensions matter when you're actually choosing, and the honest answer on all four is "it depends":

- **Cost model.** Closed APIs are pay-per-token: no upfront infrastructure cost, but spend scales linearly (or worse) with usage, and can become expensive at high volume. Open models you self-host shift the cost to compute you provision (GPUs you rent or own) — higher fixed cost, but potentially much cheaper at sustained high volume, and genuinely free (beyond electricity/hardware) when run locally via Ollama at small scale.
- **Data privacy.** With a closed API, your prompts leave your infrastructure and go to a third party's servers (even with strong contractual data-handling guarantees, as enterprise agreements and Azure OpenAI's private-networking options provide). With a self-hosted open model, your data never has to leave your own infrastructure at all. This is directly relevant to a compliance-platform background: if you're working with data subject to regulatory constraints on where it can go, "never leaves our infrastructure" is sometimes a hard requirement, not a preference — and that requirement alone can decide the model choice before capability is even discussed.
- **Customizability.** Open-weight models can be fine-tuned — you can adjust their internal weights on your own data (Chapter 14 covers this, including efficient methods like LoRA/PEFT). Most closed models offer only limited fine-tuning options (if any), because you never get access to the underlying weights.
- **Raw capability.** Being honest and current: on the hardest reasoning, coding, and multi-step-agentic tasks, closed frontier models have generally stayed somewhat ahead of open-weight alternatives — but that gap has narrowed substantially over time, and for a large share of practical business tasks (classification, extraction, summarization, straightforward Q&A), well-chosen open models are now entirely competitive. Don't assume you need the absolute frontier model for a given task; assume you need to check.

## 8. How to choose a model for a given task

A practical decision framework, stated as a set of if/then rules you can actually apply:

- **Latency-sensitive + cost-sensitive + a simple task** (classification, short extraction, simple chat) → a smaller open-weight model served via **Groq** (for speed) or **Ollama** (for zero marginal cost and full local control).
- **The hardest reasoning/coding/planning tasks, where correctness matters more than cost** → a frontier **closed model** (GPT-4-family, Claude, or Gemini) — pay the premium where the task actually demands the extra capability.
- **Data must never leave your infrastructure** (compliance, contractual, or regulatory constraint) → a **self-hosted open-weight model**, regardless of whether a closed model would otherwise be the "better" choice on capability alone — the constraint overrides the capability comparison.
- **You need enterprise compliance, support, and SLAs, but still want frontier-model capability** → **Azure OpenAI** — the same underlying GPT-4-family model, wrapped in the enterprise guarantees an organization's procurement and compliance teams require.

This is precisely the kind of judgment call implied by the work of **"bridging high-concurrency Core Java/Spring Boot enterprise platforms with modern Python/FastAPI GenAI paradigms"**: an enterprise Java platform integrating a GenAI capability is exactly the context where this framework gets applied for real — a compliance-sensitive enterprise system is a natural fit for Azure OpenAI's enterprise wrapper or a self-hosted open model behind your own API, while a lower-stakes internal tool bolted onto the same platform might be perfectly well served by a fast, cheap open model via Groq. The "right" model is never a fixed answer — it's a function of latency budget, cost budget, data-residency constraints, and task difficulty, re-evaluated per use case.

## Quick recap

- **Pretraining** — training a decoder-only Transformer on next-token prediction across massive data; capability (grammar, facts, reasoning) emerges as a byproduct of doing this one simple task extremely well at scale.
- **Tokenization (BPE)** — subword tokenization splits text into common sub-word chunks (not whole words, not raw characters), balancing vocabulary size against sequence length; this is why token counts, API costs, and context limits never map 1:1 to word counts.
- **Context window** — the max tokens (input + output combined) a model can process at once; it's grown from ~4K to 128K–1M+ tokens, but bigger isn't free: cost scales with tokens processed, and "lost in the middle" means attention is diluted over very long contexts. It's the practical reason RAG (Chapter 12) exists.
- **Instruction tuning & alignment (SFT + RLHF)** — the extra training stage, beyond pretraining, that turns a raw text-completion engine into an assistant that follows instructions and refuses harmful requests; this is why "ChatGPT" behaves differently from the raw "GPT" base model.
- **Scaling laws** — performance improves predictably as parameters, data, and compute scale together, which drove the race to bigger models — but smaller, better-curated models (the kind you'll run via Ollama) are a real, current counter-trend for cost- and latency-sensitive use cases.
- **Closed/proprietary models** — GPT-4 family (OpenAI, and Azure OpenAI as its enterprise-hosted wrapper), Claude (Anthropic), Gemini (Google) — accessed only via API, weights never exposed.
- **Open-weight models** — Llama (Meta), Mistral, and others — weights are downloadable and runnable by anyone, distinct from (rarer) fully open-source models that also release training data/code.
- **Inference providers** — Groq (custom LPU hardware for very fast inference, not training) and Hugging Face Inference API/Endpoints (hosted access to the open-model hub) let you run open models without managing infrastructure.
- **Local serving** — Ollama packages open-weight models with sensible defaults so you can run them on your own laptop/server with one command, keeping data fully local.
- **Open vs. closed trade-offs** — cost model (pay-per-token vs. your own compute), data privacy (third-party vs. your infrastructure), customizability (fine-tunable vs. mostly not), and capability (closed frontier models usually still lead on the hardest tasks, though the gap is shrinking).
- **Model choice framework** — match latency/cost/data-residency/task-difficulty to the right category (Groq/Ollama for cheap-and-fast, frontier closed models for the hardest tasks, self-hosted open models when data can't leave your infrastructure, Azure OpenAI when you need both enterprise compliance and frontier capability).
