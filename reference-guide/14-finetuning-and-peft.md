# Fine-Tuning & Parameter-Efficient Fine-Tuning (PEFT)

## Where this fits in your GenAI journey

Chapter 3 introduced instruction tuning and RLHF at a conceptual level and deliberately deferred the real depth to here. Chapter 5 introduced the Hugging Face `datasets` library and flagged that it connects forward to fine-tuning. This is that chapter — and it's a genuine jump in difficulty and resource cost compared to everything from chapters 4 through 13. Be honest with yourself going in: prompting and RAG need a laptop and an API key; real fine-tuning needs a GPU, a curated dataset, and patience. This topic is not currently represented anywhere in your `E:\GenAI` practice repo, which is worth noting as a gap — not because you'll fine-tune models every week on the job (you probably won't), but because "do I need to fine-tune, and if so how" is a core piece of judgment every GenAI engineer is expected to have, even if 90% of their actual work lives in RAG and prompting.

## 1. When you actually need fine-tuning vs. when you don't

This section comes first on purpose, because it's the step engineers skip most often, usually by jumping straight to "let's fine-tune a model" when a better prompt (chapter 4) or a RAG pipeline (chapters 10–13) would have solved the problem in an afternoon.

**Default to prompting, then RAG, before fine-tuning.** Here's the practical reasoning:

- **Prompting** is nearly free and iterates in seconds. If the model already "knows" how to do the task and just needs better instructions, examples, or formatting guidance in the prompt, that's always your first move.
- **RAG** is for when the model needs access to specific, current, or proprietary *facts* it wasn't trained on. It's more engineering effort than prompting but still no model training — you're retrieving and injecting information at query time.
- **Fine-tuning** changes the model's *weights* — its actual learned behavior. That's a fundamentally different and more expensive kind of change than either of the above, and it should be reserved for problems those two approaches genuinely can't solve.

So when does fine-tuning actually earn its cost? Three legitimate reasons:

1. **You need a very specific, reliable style/format/behavior that prompting can't lock in.** If you've tried increasingly detailed prompts and few-shot examples and the model still drifts — wrong tone, inconsistent output structure, ignoring formatting rules under load — fine-tuning can bake that behavior in far more reliably than any prompt can.
2. **You need to teach a new skill or pattern, not a new fact.** This is the single most important distinction in this whole chapter: **facts belong in RAG, skills belong in fine-tuning.** If you want the model to know your company's Q3 revenue, that's a fact — retrieve it, don't bake it in. If you want the model to reliably convert freeform customer complaints into a specific structured ticket schema the way your best support agents do it, that's a skill/pattern — fine-tuning is a reasonable tool. Facts baked into weights are hard to update (you'd have to retrain), give you no source citation (chapter 13's evaluation and grounding ideas don't apply the same way), and can go stale silently. Facts retrieved via RAG are easy to update (just change the document) and are naturally citable.
3. **You need to shrink a large general model into a smaller specialized one.** If GPT-4-class quality is overkill for a narrow, repetitive task, you can fine-tune a much smaller open model to match "good enough" quality on that narrow task specifically — cutting cost and latency dramatically for production traffic.

If none of those three apply to your problem, you probably don't need this chapter's techniques yet — and that's a completely legitimate, common conclusion for a working GenAI engineer to reach. Keep this framing in mind as you read the rest of the chapter: everything below is powerful, but it's a bigger hammer than most nails need.

## 2. Full fine-tuning, explained plainly, and why it's expensive

**Full fine-tuning** means taking a pretrained model and continuing to train it on your own examples, updating *every single one* of its parameters (weights) in the process — all several billion of them, for anything beyond a toy model.

Here's why that's so expensive, concretely. To update weights during training, you don't just need to store the weights themselves — you also need, for every single parameter:

- The weight itself (its current value).
- Its **gradient** (how much and in which direction that weight should change, computed during backpropagation).
- **Optimizer state** — for a common optimizer like Adam, this is typically two additional running-average values per parameter (first and second moment estimates).

That means for every parameter you're training, you're often carrying roughly 3–4x its own memory footprint in additional bookkeeping, on top of storing activations for backpropagation. A 7-billion-parameter model stored in 16-bit precision takes about 14 GB just for the weights. Add gradients (another ~14 GB), and Adam's optimizer states (another ~28 GB or more), and you can easily be looking at 60–80+ GB of GPU memory *before* you've accounted for activations and batch data — for a model that's considered small by modern standards. That's why full fine-tuning of even a "small" 7B model typically requires multiple high-end datacenter GPUs working together, not something that fits on a single consumer card. For an individual engineer or a small team without serious infrastructure budget, full fine-tuning of any model beyond the smallest open models is simply impractical.

## 3. The big idea behind PEFT

**PEFT (Parameter-Efficient Fine-Tuning)** is a family of techniques built around one core idea: instead of updating *all* the model's weights, **freeze the original pretrained weights entirely** — leave them untouched — **and train only a small number of new, additional parameters** that get combined with the frozen weights at inference time.

Why this works at all: a pretrained model has already learned an enormous amount of general language ability during pretraining. Adapting it to a new task or style usually doesn't require rewriting that whole foundation — it requires a comparatively small, targeted nudge on top of it. PEFT techniques are built to deliver exactly that nudge, cheaply.

The practical payoff is dramatic: because the frozen weights don't need gradients or optimizer states (they're not being updated), the memory required drops enormously — often to a small fraction of what full fine-tuning needs — while still producing a model that behaves meaningfully differently for your task. This is what makes fine-tuning tractable on a single GPU, sometimes even a consumer one.

## 4. LoRA (Low-Rank Adaptation), explained with genuine intuition

**LoRA (Low-Rank Adaptation)** is, by a wide margin, the most widely used PEFT technique today, so it's worth understanding the actual mathematical insight behind it, not just treating it as a magic config flag.

**The problem LoRA solves:** when you fine-tune a weight matrix in a neural network, what you're really learning is a *change* to that matrix — call the original weight matrix `W`, and the fine-tuned version becomes `W + ΔW`, where `ΔW` is the "update" learned from your training data. In full fine-tuning, `ΔW` is a full matrix, the same size as `W` itself. If `W` is a 4096×4096 matrix, `ΔW` is also 4096×4096 — that's about 16.7 million trainable numbers, for just *one* weight matrix in *one* layer of the model.

**LoRA's insight:** instead of learning `ΔW` directly as one huge matrix, learn it as the *product* of two much smaller matrices, `A` and `B`, where `ΔW ≈ B × A`. If `A` is 4096×8 and `B` is 8×4096 (using a small "rank" of 8 — explained below), then instead of training 16.7 million numbers, you're training `(4096 × 8) + (8 × 4096) = 65,536` numbers — about **0.4% of the original parameter count** for that matrix. This works because, empirically, the *useful* changes needed to adapt a pretrained model to a new task tend to be "low-rank" — they don't need the full expressive freedom of an arbitrary matrix; a much lower-dimensional update captures most of the useful adaptation. "Low-rank" here just means: expressible using far fewer independent dimensions than the full matrix technically has.

At inference time, the frozen `W` and the learned `B × A` are simply added together (or `B × A` is kept separate and applied on the fly) — the model behaves as if it had the full `W + ΔW`, but you only ever had to train and store the tiny `A` and `B` matrices.

### LoRA in code (illustrative)

```python
# Illustrative — uses a small open model so this is conceptually runnable
# pip install transformers peft accelerate datasets bitsandbytes

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # small, open, instruction-tuned

base_model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

lora_config = LoraConfig(
    r=8,                     # rank — size of the A/B matrices. Higher r = more
                             # expressive power, but more trainable parameters.
                             # 4-16 is a common starting range.
    lora_alpha=16,           # scaling factor applied to the LoRA update before
                             # it's added to the frozen weights. Roughly controls
                             # how strongly the adapter influences the output;
                             # commonly set to 2x the rank as a starting point.
    target_modules=["q_proj", "v_proj"],  # which layers get LoRA adapters —
                             # typically the attention projection layers;
                             # this is where the "A" and "B" matrices get inserted
    lora_dropout=0.05,       # dropout applied inside the adapter during training,
                             # a regularization technique to reduce overfitting
    task_type=TaskType.CAUSAL_LM,
)

peft_model = get_peft_model(base_model, lora_config)
peft_model.print_trainable_parameters()
# Typical output looks like:
# trainable params: 1,081,344 || all params: 494,994,432 || trainable%: 0.2184
```

Notice the last line: only ~0.2% of the model's total parameters are actually being trained. Everything else is frozen. After training, `peft_model.save_pretrained(...)` saves *only* the small LoRA adapter weights (often just a few megabytes), not a full copy of the base model. That adapter can later be loaded on top of the same base model at inference time — and because adapters are small, it's common to keep several task-specific LoRA adapters around and swap them on top of one shared frozen base model.

## 5. QLoRA — combining LoRA with quantization

**QLoRA** combines two ideas you now have both halves of (LoRA above, quantization in the next section): it takes the frozen base model and **quantizes** it down to 4-bit precision to shrink its memory footprint, while still training small LoRA adapter matrices (kept in higher precision) on top of it.

The two efficiency gains stack:

- **LoRA** gives you training efficiency — you only compute gradients and optimizer states for the tiny adapter matrices, not the whole model.
- **Quantization** gives you memory efficiency — the frozen base model, which normally dominates memory usage, now takes roughly a quarter of the space it would at 16-bit.

Combined, QLoRA is specifically what makes it realistic to fine-tune genuinely large models — including 70-billion-parameter-class open models — on a single consumer or prosumer GPU (for example, a 24–48 GB card), something that would be completely out of reach for full fine-tuning and difficult even for plain LoRA on an unquantized base model. If you take away one practical fact from this chapter for real-world use, it's this: **QLoRA is usually the default starting point** for anyone fine-tuning an open model without access to a multi-GPU cluster.

```python
# Illustrative — QLoRA setup sketch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # load frozen base weights in 4-bit
    bnb_4bit_quant_type="nf4",               # a quantization scheme tuned for
                                              # typical neural network weight
                                              # distributions
    bnb_4bit_compute_dtype=torch.bfloat16,   # compute still happens in a higher
                                              # precision for stability
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)

base_model = prepare_model_for_kbit_training(base_model)  # peft helper that
                                                            # readies a quantized
                                                            # model for LoRA training

lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
                          lora_dropout=0.05, task_type="CAUSAL_LM")
qlora_model = get_peft_model(base_model, lora_config)
```

## 6. Quantization, explained precisely

**Quantization** means storing a model's weights using fewer bits per number than the format it was trained in.

Model weights are normally stored as floating-point numbers — commonly **16-bit** (often called FP16 or BF16) or, less commonly today, **32-bit** (FP32) floating point. Quantization stores those same weights using fewer bits — commonly **8-bit** or **4-bit** representations instead. This trades a small amount of numerical precision (each weight is now a coarser approximation of its original value) for a large reduction in memory footprint: a 4-bit version of a model needs roughly a quarter of the memory of its 16-bit counterpart, and often runs inference faster too, since moving less data around is frequently the bottleneck, not raw compute.

You'll encounter several specific formats and tools built around this idea:

- **GGUF** — a file format for storing quantized models, designed for efficient CPU and consumer-GPU inference. This is worth a direct callback: **GGUF is the format Ollama uses under the hood** (chapter 6). Every time you've pulled and run a model through Ollama, you've been using a quantized, GGUF-packaged model without necessarily registering that's what was happening — this chapter is the concept underneath that convenience.
- **GPTQ** and **AWQ** — both are *post-training quantization* methods, meaning they take an already-trained model and quantize it afterward (as opposed to quantizing during training, as QLoRA effectively works around). They differ in the algorithmic details of how they decide which precision to preserve where, but both aim for the same goal: a smaller, faster model with minimal quality loss.
- **`bitsandbytes`** — the library most commonly used inside the Hugging Face ecosystem for 8-bit and 4-bit quantization, including as the underlying mechanism for QLoRA (as seen in the `BitsAndBytesConfig` above). When you see `load_in_4bit=True` or `load_in_8bit=True` in Hugging Face code, this is the library doing the work.

## 7. Other PEFT techniques, briefly

LoRA dominates in practice today, which is why it got the deep treatment above — but it's one point on a broader spectrum of "freeze most of the model, train a little bit extra" strategies. Two other families worth recognizing by name:

- **Prefix Tuning and Prompt Tuning** — instead of modifying any weights at all, these approaches learn a small set of additional "virtual tokens" (continuous vectors, not actual words) that get prepended to the input at each layer (prefix tuning) or just the input embedding (prompt tuning). The base model stays completely frozen; only these extra learned vectors are trained. Conceptually, it's like learning an optimal "hidden prompt" rather than writing one by hand.
- **Adapters** — small additional neural network layers (typically a down-projection, a nonlinearity, and an up-projection) literally inserted between the existing layers of a pretrained model. The original layers stay frozen; only these small inserted adapter layers are trained. This was one of the earliest PEFT ideas and conceptually is a cousin of LoRA's approach, just structured as literal extra layers rather than a low-rank weight update.

Both are useful to recognize in papers, library documentation, or job descriptions, but for hands-on work today, LoRA and QLoRA are what you'll reach for the vast majority of the time.

## 8. The full practical fine-tuning workflow

Here's how these pieces fit together into an actual project, grounded in the Hugging Face ecosystem from chapter 5.

**Step 1 — Prepare your dataset.** This is, bluntly, the step most likely to determine whether your fine-tune succeeds or fails. Chapter 5 introduced the `datasets` library for loading and manipulating data; here is its payoff. Your dataset is typically a set of (instruction, ideal response) pairs, or (prompt, chosen response, rejected response) triples for preference-based methods (section 9). The quality, consistency, and formatting of these examples matters enormously — arguably *more* than prompt wording matters for prompting, because the model is learning statistical patterns directly from these examples, including any inconsistencies, typos, or formatting drift you didn't intend to teach it. Garbage in, garbage out — but amplified, because it gets baked into weights rather than just influencing one inference call.

**Step 2 — Choose a base model.** Usually, you want an already instruction-tuned open model (one that's been through the SFT step described in section 9) as your starting point, not a raw pretrained base model — unless you're doing something genuinely specialized like teaching a completely new input format the instruction-tuned version might resist. Starting from an instruction-tuned model means you're refining existing good behavior rather than teaching the model to follow instructions from scratch.

**Step 3 — Set up your LoRA/QLoRA config**, as shown in sections 4–5.

**Step 4 — Train.**

```python
# Illustrative — SFTTrainer-style fine-tuning sketch (trl library)
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

train_dataset = load_dataset("your_org/your_instruction_dataset", split="train")
# Expected shape: each row has something like {"prompt": ..., "response": ...}

training_args = SFTConfig(
    output_dir="./lora-finetune-output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
)

trainer = SFTTrainer(
    model=qlora_model,            # the PEFT-wrapped model from section 5
    train_dataset=train_dataset,
    args=training_args,
)

trainer.train()
trainer.save_model("./lora-finetune-output")  # saves only the small adapter weights
```

**Step 5 — Evaluate against the base model on held-out examples.** Don't just eyeball a few outputs and declare victory. Hold out a slice of your dataset the model never saw during training, run both the base model and your fine-tuned model on it, and compare — ideally using the structured evaluation approaches chapter 13 covered (automated metrics, LLM-as-judge comparisons, or human review on a representative sample). You're checking two things: did the fine-tune actually improve the target behavior, and did it *regress* anything the base model used to do well (a real risk called catastrophic forgetting, more common in full fine-tuning but not impossible with PEFT either).

**Step 6 — Decide: merge or keep the adapter separate.** You have two deployment options. You can call `merged_model = peft_model.merge_and_unload()` to bake the LoRA weights directly into the base model's weights, producing one standalone model — simpler to deploy as a single artifact, but you lose the ability to swap adapters on and off. Or you can keep the adapter as a separate small file and load it on top of the shared base model at inference time — more flexible (swap between several task-specific adapters on one base model, or roll back instantly), and much cheaper to store multiple versions of, since each adapter might be a few megabytes while the base model is gigabytes.

## 9. Instruction tuning and RLHF/DPO, now in full depth

Chapter 3 introduced this at a high level and promised this chapter would go deeper. Here's the full standard alignment pipeline used to turn a raw pretrained language model (good at predicting plausible next text, not necessarily good at being a helpful, safe assistant) into something like ChatGPT or Claude.

**(a) Supervised Fine-Tuning (SFT).** This is exactly the fine-tuning process from section 8, applied to a specific goal: take a base pretrained model and fine-tune it on a curated set of high-quality (instruction, ideal response) pairs — usually written or carefully curated by human annotators following detailed guidelines. The model isn't learning new facts here; it's learning the *format and style* of being a helpful assistant: answering a question directly instead of just continuing it as text, following instructions, using a consistent tone, refusing clearly inappropriate requests, and so on. This is the first and most essential step in the whole pipeline — in fact, "instruction-tuned" models (the kind section 8 recommended starting from) are exactly models that have been through this SFT step.

**(b) Reward modeling.** SFT alone gets you a model that *follows the format* of being helpful, but it doesn't tell you, among several plausible responses, which one humans actually prefer. To capture that, you train a separate model — the **reward model** — on human preference data: human annotators are shown two (or more) candidate responses to the same prompt and asked to pick which one they prefer. The reward model learns to predict that preference, producing a single score for "how good is this response" that approximates human judgment, without needing a human in the loop for every evaluation afterward.

**(c) RLHF (Reinforcement Learning from Human Feedback).** With a trained reward model in hand, you use it as an automated feedback signal to further adjust the SFT model's behavior through reinforcement learning — the model generates a response, the reward model scores it, and that score is used to nudge the model's parameters toward producing higher-scoring responses in the future. **PPO (Proximal Policy Optimization)** is the classic reinforcement learning algorithm used for this step. The practical upshot: the model keeps being pushed, response after response, toward whatever the reward model has learned humans tend to prefer — more helpful, better formatted, safer, less evasive, depending on what the preference data emphasized.

**(d) DPO (Direct Preference Optimization) — the modern, simpler alternative.** RLHF via a separate reward model plus full PPO training is a genuinely complex, multi-stage pipeline — you need to train and maintain a whole extra model (the reward model) and set up real reinforcement learning infrastructure, which is finicky to get stable. **DPO** achieves a similar alignment effect through a more direct route: it trains straight on the preference pairs themselves (a prompt with a "chosen" response and a "rejected" response) using a loss function that directly increases the model's preference for the chosen response over the rejected one — no separate reward model, no RL loop required. This is why DPO has become popular with teams who want to do some of their own preference alignment without taking on RLHF's full operational complexity: it gets you a meaningful chunk of the same benefit with a training setup that looks much more like the ordinary supervised fine-tuning you already know how to run.

A simple mental model for the whole pipeline: **pretraining** teaches the model language and knowledge in general; **SFT** teaches it the shape of being an assistant; **reward modeling + RLHF (or DPO directly)** teaches it which of several assistant-shaped answers humans actually like best.

## 10. A realistic cost/effort comparison

Keep this table in mind any time you're deciding what to actually build:

| Approach | Rough effort/cost | What you need | When it's the right call |
|---|---|---|---|
| **Prompting** (ch. 4) | Minutes; free beyond API costs | Just the model/API access | Default first move, almost always |
| **RAG** (ch. 10–13) | Hours to days of engineering | Document pipeline, vector store, no model training | Model needs access to specific/current/proprietary facts |
| **PEFT/LoRA or QLoRA fine-tuning** | Hours to about a day of training | A training dataset, one GPU | Need a specific reliable style/skill prompting can't lock in, or a smaller specialized model |
| **Full fine-tuning** | Days, serious infrastructure | Multi-GPU cluster, large dataset | Rare for individuals/small teams; usually only at organizations with the hardware already |
| **Full RLHF/alignment pipeline** | Weeks+, specialized team | Human preference data collection, a reward model, RL infrastructure | Essentially only large labs building general-purpose assistants from scratch |

The honest takeaway, and the reason most GenAI engineering work in the real world leans on prompting, RAG, and at most PEFT: a full RLHF pipeline requires standing up human data collection processes, training and validating a separate reward model, and running genuinely tricky reinforcement learning infrastructure. That's a specialized, resource-intensive undertaking that only makes sense for teams building general-purpose foundation models. For everyone else — which is most GenAI engineers, including you — the practical skill isn't "know how to run RLHF yourself." It's knowing this whole ladder exists, knowing roughly what each rung costs, and climbing only as high as the problem actually requires. Most of the time, that's rung one or two.

## Quick recap

- **Decision-first framing**: always check whether prompting or RAG solves the problem before reaching for fine-tuning — fine-tuning is for teaching skills/style/format, not facts (facts belong in RAG).
- **Full fine-tuning**: updates every parameter; requires storing gradients + optimizer state for all of them (often 3–4x the model's own memory), making even a 7B model require serious multi-GPU hardware.
- **PEFT (the big idea)**: freeze the pretrained weights, train only a small number of new additional parameters combined with the frozen weights at inference time.
- **LoRA**: learns the weight update as the product of two small matrices (`B × A`) instead of one huge matrix — cuts trainable parameters for a layer to a small fraction (often under 1%) of the full update size.
- **`LoraConfig` key parameters**: `r` (rank — expressiveness vs. parameter count tradeoff), `lora_alpha` (scaling factor for the adapter's influence), `target_modules` (which layers get adapted), `lora_dropout` (regularization).
- **`get_peft_model(...)`**: wraps a base model with LoRA adapters; after training, only the small adapter weights need to be saved, not a full model copy.
- **QLoRA**: LoRA training on top of a 4-bit-quantized frozen base model — combines training efficiency (LoRA) with memory efficiency (quantization), making 70B-class fine-tuning possible on one consumer/prosumer GPU.
- **Quantization**: storing weights in fewer bits (commonly 8-bit or 4-bit instead of 16/32-bit) — a 4-bit model needs roughly a quarter the memory, often with faster inference, at a small precision cost.
- **GGUF, GPTQ, AWQ, `bitsandbytes`**: GGUF is Ollama's underlying format (chapter 6 callback); GPTQ/AWQ are post-training quantization methods; `bitsandbytes` is the Hugging Face ecosystem's standard library for 8-bit/4-bit quantization, including QLoRA.
- **Prefix/Prompt Tuning**: learn small "virtual token" vectors prepended to input instead of touching any weights.
- **Adapters**: small extra trainable neural network layers inserted between a model's frozen existing layers.
- **Practical workflow**: curate a quality dataset (chapter 5's `datasets` library) → pick an instruction-tuned base model → configure LoRA/QLoRA → train with an `SFTTrainer`-style setup → evaluate against the base model on held-out data (chapter 13 callback) → merge the adapter or keep it separate for deployment.
- **SFT**: fine-tune on curated (instruction, ideal response) pairs so the model learns the shape/style of being a helpful assistant.
- **Reward modeling**: train a separate model to predict human response preferences from comparison data.
- **RLHF**: use the reward model as a training signal to further adjust the SFT model via reinforcement learning (PPO is the classic algorithm).
- **DPO**: trains directly on chosen-vs-rejected preference pairs, skipping the separate reward model and full RL loop — a simpler, increasingly popular alternative to classic RLHF.
- **Cost ladder**: prompting (minutes) < RAG (hours–days) < PEFT/LoRA (hours–a day, one GPU) < full fine-tuning (days, multi-GPU) < full RLHF pipeline (weeks+, human data + reward model + RL infra) — most real GenAI engineering work stays on the first two or three rungs, by design, not by lack of skill.
