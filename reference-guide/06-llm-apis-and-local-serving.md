# LLM APIs & Local Serving

## Where this fits in your GenAI journey

Chapter 4 taught you how to *shape* a request to a language model — system messages, user messages, prompt templates. Chapter 5 showed you Hugging Face's open-model ecosystem. This chapter answers the question every one of those examples has been quietly skipping past: how does that request actually get from your Python process to a running model, and back? You'll ground this entirely in code that already exists in `E:\GenAI` — OpenAI, Groq, and Ollama all appear in your own notebooks — plus one new, clearly-labeled provider (Azure OpenAI) that matches a line on your resume but hasn't shown up in your repo yet.

## 1. The shared mental model across every provider

Before touching any specific provider, it's worth naming the shape that all of them share, because once you see it, every new provider is just "fill in these same four blanks differently":

1. **An API key (or some other credential)** — proves who's calling and whose bill gets charged (or, for Azure, whose Azure subscription and access policy applies).
2. **A base URL / endpoint** — where the request is physically sent. For OpenAI it's fixed (`api.openai.com`). For Azure OpenAI it's *your* Azure resource's URL. For Groq it's `api.groq.com`. For Ollama it's `localhost` — your own machine.
3. **A model name string** — which model, behind that endpoint, should answer. `"gpt-4o"`, `"openai/gpt-oss-120b"`, `"gemma:2b"` — just a string the provider uses to route your request.
4. **A messages array** — the system/user/assistant structure from Chapter 4, sent as the actual payload.
5. **A response** containing the generated text, plus **usage metadata** (prompt tokens, completion tokens, total tokens) that providers use to bill you and that you'll use later to monitor cost.

Every snippet in this chapter is a variation on exactly this. If you can point at the API key, the endpoint, the model name, and the messages array in one provider's code, you can find the equivalent four things in any other provider's code — including ones this guide never covers.

## 2. OpenAI's API directly

Your own repo's first LangChain example, `4 - langchain/1.1-openai/1.1.1-GettingStarted.ipynb`, sets up the pattern you'll reuse everywhere else in this chapter: load secrets from a `.env` file, then build a chat model object.

```python
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")
```

`load_dotenv()` (from the `python-dotenv` package) reads a local `.env` file in your project root and injects its key-value pairs into `os.environ`, so the rest of your code can read them with `os.getenv(...)` as if they were normal environment variables. Your repo's `.env.example` at `E:\GenAI\.env.example` documents exactly which keys the project expects (`GROQ_API_KEY`, `OPENAI_API_KEY`, `LANGCHAIN_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`, and the LangSmith tracing variables) without containing any real secret — that's the template you copy to a real `.env` and fill in locally. Section 8 below goes deeper on why this split matters.

The notebook's actual model-building line is commented out in favor of Groq (more on why in Section 4), but the direct-OpenAI shape is right there, and reappears live, uncommented, in `4 - langchain/1.1-openai/1.1.2-Simpleapp.ipynb`:

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
```

`ChatOpenAI` is LangChain's wrapper around OpenAI's Chat Completions API. Constructing it with just a `model` string works because `ChatOpenAI` automatically reads `OPENAI_API_KEY` out of the environment — this is the "API key" piece of the shared mental model, supplied implicitly. The "endpoint" piece is also implicit: unless told otherwise, it defaults to `api.openai.com`.

Once you have `llm`, the call shape from `1.1.1-GettingStarted.ipynb` is the same regardless of which provider built `llm`:

```python
result = llm.invoke("What is generative AI?")
print(result)
```

And wiring it into the prompt templates from Chapter 4 looks like this (also from `1.1.1-GettingStarted.ipynb`):

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an expert AI Engineer. Provide me answers based on the questions"),
        ("user", "{input}")
    ]
)

chain = prompt | llm
response = chain.invoke({"input": "Can you tell me about Langsmith?"})
print(response)
```

That `prompt | llm` pipe is LangChain's chain syntax: the prompt template's output (a formatted messages array) becomes the input to the model. This is the same system/user message structure from Chapter 4, just assembled by a template instead of typed out by hand.

## 3. Azure OpenAI — what's actually different from plain OpenAI

> **Note:** the following snippet is **illustrative** — `AzureChatOpenAI` does not currently appear anywhere in your `E:\GenAI` repo. It's included here because "Azure OpenAI (GPT-4)" is a named line on your resume, and the difference from plain OpenAI is almost entirely about *where the model runs and how you authenticate*, not about the model itself.

Azure OpenAI serves the *same* underlying GPT models (GPT-4, GPT-4o, and so on) that OpenAI's own API serves. The reason a company chooses Azure OpenAI instead of calling OpenAI directly is almost never "better model quality" — it's organizational and regulatory:

- **Data residency** — your prompts and completions can be guaranteed to stay within a specific Azure region (e.g., only within the EU, or only within a specific US region), which matters for data-protection rules that restrict where data may physically be processed.
- **Compliance boundary** — the traffic flows through your own company's Azure subscription, under your company's existing compliance certifications (SOC 2, HIPAA, FedRAMP, etc.), rather than through a separate third-party vendor relationship with OpenAI directly. This is directly relevant background if your work has touched compliance-sensitive platforms.
- **Enterprise SLA and support** — Azure OpenAI deployments come with Microsoft's enterprise support and uptime commitments, billed through the same Azure invoice as the rest of a company's cloud spend, rather than a separate OpenAI bill.
- **Network isolation** — Azure OpenAI resources can sit inside a company's private virtual network (VNet), so model traffic never has to leave a controlled network boundary — something a public `api.openai.com` endpoint can't offer.

Practically, that shows up as three extra pieces of required configuration that plain `ChatOpenAI` doesn't need, mapping directly onto the shared mental model from Section 1 — they're really just a more specific *endpoint* and *model name*:

```python
# ILLUSTRATIVE — not yet present in this repo; shown for the Azure OpenAI resume line.
from langchain_openai import AzureChatOpenAI

llm = AzureChatOpenAI(
    azure_endpoint="https://<your-resource-name>.openai.azure.com/",
    azure_deployment="<your-deployment-name>",   # NOT a raw model name like "gpt-4o"
    api_version="2024-10-21",
    api_key="...",   # or Azure AD / managed-identity auth instead of a raw key
)

response = llm.invoke("What is generative AI?")
```

What each field means, and why plain OpenAI doesn't need it:

- **`azure_endpoint`** — your organization's own Azure OpenAI *resource* URL, unique per Azure subscription and region. Plain OpenAI has one shared public endpoint for everyone; Azure gives every customer their own.
- **`azure_deployment`** — in Azure OpenAI, you don't just ask for `"gpt-4o"` by name. An administrator first *deploys* a specific model version to your resource under a deployment name you choose (e.g., `"prod-gpt4o"`), and you call that deployment name. This indirection is what lets an org pin a specific model version, control which models are available to which teams, and roll deployments forward deliberately rather than inheriting OpenAI's latest default silently.
- **`api_version`** — Azure's APIs are versioned by date (e.g., `2024-10-21`) because Azure OpenAI's REST surface evolves on its own schedule, somewhat independent of OpenAI's public API. Plain OpenAI's API doesn't require you to pin a version string this way.
- **Authentication** — Azure supports a plain resource API key (shown above, simplest), but production Azure setups more often use **Azure AD (Microsoft Entra ID)** authentication or **managed identity**, so the application authenticates as an Azure identity with role-based permissions instead of holding a long-lived static key at all. That's a meaningfully stronger security posture than a key sitting in `.env`, and is exactly the kind of secrets-management upgrade Section 8 and Chapter 17 discuss.

Everything *after* constructing `llm` — `.invoke(...)`, piping into a `ChatPromptTemplate`, parsing output — is identical to plain `ChatOpenAI`. That's the point: the provider-specific differences live entirely in how the client object gets built, never in how you use it afterward.

## 4. Groq — what makes it different, and why someone would choose it

This is where your repo gets interesting, because **Groq is the provider your actual working code already leans on most**, not OpenAI.

First, the conceptual distinction that explains everything else: **Groq does not train or own any of the models it serves.** It's not a competitor to OpenAI or Meta the way, say, Anthropic is — it's an **inference provider**: a company that built custom chips called **LPUs (Language Processing Units)**, hardware purpose-built for running already-trained models as fast as physically possible, rather than general-purpose GPUs repurposed for the job. Groq hosts open-weight models — Llama, Mixtral, and (as your own code shows) OpenAI's open-weight `gpt-oss` models — on that hardware and sells access to it by the token, usually at both lower latency and lower cost than running the same open model yourself on rented GPUs.

Why does that speed matter enough to design around? Because of **agentic workflows** (the subject of later chapters — see Chapters 8 and 15): a single user request to an agent can trigger a *chain* of sequential LLM calls — "decide which tool to call," "read the tool's output," "decide the next step," "format the final answer" — and your `0- PROJECTS\MCP\mcp_client.py` is a working example of exactly that pattern. Each hop adds its own latency, and those hops are sequential, not parallel, so they stack. A provider that answers in a few hundred milliseconds instead of a couple of seconds turns a sluggish multi-step agent into one that feels instant, which is precisely why Groq is a popular choice for tool-calling agents specifically, independent of which underlying model you pick.

Your `mcp_client.py` shows the direct `ChatGroq` pattern, used for exactly this kind of agentic tool-calling loop:

```python
from langchain_groq import ChatGroq

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)
llm_with_tools = llm.bind_tools(tools)
```

Note the model name: `"openai/gpt-oss-120b"` is one of OpenAI's own **open-weight** models (separate from OpenAI's closed, API-only GPT-4-family models) — and Groq is simply the hardware/hosting layer running it. That's the inference-provider distinction made concrete: the same string shows up as the *model* regardless of who serves it, but here the *provider* field says Groq, not OpenAI.

`6 - UpdatedLangchain\updatedlangchain\2-modelintegration.ipynb` shows the same model called two different ways — directly, and through LangChain's provider-agnostic entry point (the subject of Section 6):

```python
# Direct ChatGroq construction
from langchain_groq import ChatGroq
model = ChatGroq(model="openai/gpt-oss-120b")
response = model.invoke("Why do parrots talk?")

# Same model, via LangChain's unified init_chat_model
from langchain.chat_models import init_chat_model
model = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq"
)
response = model.invoke("Why do parrots talk?")
```

Both produce the same kind of response object; `init_chat_model` just adds one more layer of indirection, which is exactly the payoff Section 6 builds on.

## 5. Ollama — running models entirely on your own machine

Ollama is the provider in your resume and repo that doesn't call out to the internet at all. Concretely, Ollama is a small local program that bundles three things together: (1) the raw weights of an open model, (2) a lightweight local server that exposes those weights over a simple HTTP API on `localhost`, and (3) sensible default run configuration (context length, quantization, chat template) so you don't have to hand-tune any of it yourself. Running `ollama pull gemma:2b` downloads the model's weights once; `ollama run gemma:2b` (or just letting a client library open a connection) starts serving it locally — no account, no API key, no network call to any cloud provider required after the initial download.

Your `4 - langchain\1.2-ollama\app.py` is a small Streamlit app built entirely on this:

```python
from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the question asked"),
        ("user", "Question:{question}")
    ]
)

st.title("Langchain Demo With Gemma Model")
input_text = st.text_input("What question you have in mind?")

llm = Ollama(model="gemma:2b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))
```

Notice that `Ollama(model="gemma:2b")` is the *only* line in this whole app that's different from the OpenAI or Groq versions — no API key, no base URL override, nothing. That's because, by default, the LangChain Ollama integration just talks to `http://localhost:11434`, where the Ollama server is already listening. Mapped back onto Section 1's shared mental model: the "API key" is simply absent (your own machine doesn't need to authenticate to itself), and the "endpoint" is `localhost` instead of a cloud URL.

Your `1.2.1-Simpleapp.ipynb` notebook also uses Ollama for something other than chat completion — **embeddings** (vector representations of text, used for retrieval, covered properly in the RAG chapter):

```python
from langchain_ollama import OllamaEmbeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
```

This matters because it shows Ollama isn't limited to chat models — it serves embedding models locally too, which is relevant any time you want to build a retrieval pipeline without sending your document text to any cloud embedding API.

**When you'd reach for Ollama:**
- You're iterating heavily during development and don't want every test run to cost real tokens or count against a rate limit.
- You're working with sensitive or regulated data that shouldn't leave your machine at all.
- You want to prototype or develop fully offline (on a plane, in a restricted network environment, etc.).

**When you wouldn't:**
- You need the single best-quality model available — the strongest closed models (GPT-4-class, Claude, Gemini) are still generally ahead of what's practical to run locally, especially on consumer hardware.
- Your machine's GPU/CPU and RAM aren't enough to run the model size you need at a usable speed — larger open models need real GPU memory, and a laptop CPU can make even small models feel sluggish.
- You need to serve many concurrent users — Ollama on a single machine doesn't give you the horizontal scaling, load balancing, or uptime guarantees a managed cloud API does out of the box.

## 6. LangChain's unified interface across all of these

Here's the payoff for everything above. You've now seen three different constructors — `ChatOpenAI`, `ChatGroq`, `Ollama` — each with a provider-specific class name and provider-specific required arguments. That's fine for a quick notebook, but it means your *application* code is coupled to whichever provider you picked when you wrote it.

Your own `2-modelintegration.ipynb` already demonstrates the fix: LangChain's `init_chat_model`, which takes a generic `model` string and a `model_provider` string, and hands back an object that behaves identically to any of the provider-specific classes above — same `.invoke(...)`, same `.stream(...)`, same `.batch(...)`:

```python
from langchain.chat_models import init_chat_model

# OpenAI — model_provider inferred from the model name's default
model = init_chat_model("gpt-4.1")
response = model.invoke("Hello How are you?")

# Google Gemini
model = init_chat_model(
    model="models/gemini-3.5-flash",
    model_provider="google_genai"
)
response = model.invoke("Why do parrots talk?")

# Groq
model = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq"
)
response = model.invoke("Why do parrots talk?")
```

The entire rest of your application — the prompt templates, the chains, the output parsers, the retrieval logic — never needs to know or care which of these three ran. Swapping providers becomes a **one-line config change** (change the `model` string and `model_provider` argument, maybe swap which API key is loaded) instead of a code rewrite across every file that constructs a model. That's not a minor convenience: it's what lets you develop against free, fast, local Ollama, and ship against Azure OpenAI or Groq, without touching your chain logic at all — and it's exactly the foundation Chapter 7's chain-building patterns are built on top of.

The same notebook also shows two capabilities that work identically regardless of provider, once you're using this unified interface — worth knowing now because you'll reach for both constantly:

```python
# Streaming — process output as it's generated, instead of waiting for the full response
for chunk in model.stream("Write me a 200 words paragraph on Artificial Intelligence"):
    print(chunk.text, end=" ", flush=True)

# Batching — send several independent prompts in parallel instead of one at a time
responses = model.batch([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?"
], config={"max_concurrency": 5})
```

## 7. Practical comparison table

| | **OpenAI / Azure OpenAI** | **Groq** | **Ollama (local)** | **Hugging Face Inference API** (Ch. 5) |
|---|---|---|---|---|
| **Cost model** | Pay per token; Azure bills through your Azure subscription alongside other cloud spend | Pay per token, often cheaper than closed-model APIs for comparable open models | Free after the one-time download — no per-token or per-request cost | Free tier with rate limits; paid tiers/dedicated endpoints for scale |
| **Latency** | Good; varies by model size and load | Very low — custom LPU hardware is built specifically to minimize this | Depends entirely on your own hardware (can be very fast on a good GPU, slow on CPU-only) | Variable; shared infrastructure, can queue under load |
| **Data privacy** | Leaves your machine; Azure adds region/network controls and compliance certifications OpenAI's public API doesn't offer | Leaves your machine; Groq's own infrastructure and policies apply | Never leaves your machine — strongest privacy guarantee of the four | Leaves your machine; subject to Hugging Face's hosting policies |
| **Setup complexity** | Low (API key) for OpenAI; higher for Azure (resource + deployment + versioning + often AD auth) | Low — API key only | Moderate — install Ollama, pull model weights, ensure enough local compute | Low — API token only |
| **Best-fit use case** | Best available closed-model quality (OpenAI); same quality inside an enterprise compliance/network boundary (Azure) | Latency-sensitive, multi-step agentic workflows calling open-weight models | Private/offline prototyping, heavy iterative dev/testing with zero per-call cost | Quick access to a huge range of open models without hosting anything yourself |

## 8. API key and secrets management, done right

Every provider above except local Ollama needs a credential, and your repo already follows the right basic pattern: secrets live in a local `.env` file (never committed), loaded at runtime via `python-dotenv`'s `load_dotenv()`, and read through `os.getenv(...)`. Your `.env.example` at `E:\GenAI\.env.example` is the template version of this — it documents every key the project expects (`GROQ_API_KEY`, `OPENAI_API_KEY`, `LANGCHAIN_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`) with placeholder values, so the real `.env` (which does hold live secrets) can safely be excluded from git via `.gitignore` while the *shape* of what's needed stays documented and shareable.

The rule this encodes: **credentials belong in environment variables (or better, a secrets manager), never hardcoded in source files and never committed to version control.** A key hardcoded into a notebook cell is a key that ends up in your git history forever, readable by anyone who ever gets repo access, even after you "remove" it in a later commit.

That said, a local `.env` file is a *development-time* convenience, not a production answer, and it's worth being honest about why: a `.env` file is just a plaintext file sitting on disk — anyone with filesystem access to that machine can read every secret in it, there's no audit log of who read which key when, and there's no mechanism for automatic rotation. In production, this job is handled instead by a dedicated **secrets manager** — services like **Azure Key Vault** or **AWS Secrets Manager** — which store credentials encrypted at rest, grant access by identity and role rather than by filesystem permission, log every access, and support automatic rotation without redeploying application code. Chapter 17 covers this production hardening in depth; for now, the mental model to carry forward is simple: `.env` + `load_dotenv()` while you're developing locally, a managed secrets service once that code runs anywhere else.

## 9. Rate limits, retries, and timeouts when calling any of these APIs

Every provider in this chapter — including your own locally-run Ollama server — enforces some form of limit on how fast you can call it: cloud providers cap requests-per-minute and tokens-per-minute per API key/account; a local Ollama server is limited by your own CPU/GPU's throughput. The practical consequence is the same one piece of advice, repeated for every single call shown above: **an LLM call is just another network call**, with every failure mode a network call can have — it can time out, get rate-limited (HTTP 429), fail transiently, or simply take longer than your application is willing to wait.

Production code calling any of these providers should, at minimum:

- Set an explicit **timeout** on every call, rather than trusting the client library's default — a hung request to any provider should fail fast enough that your application can respond (even with a "try again" message) instead of leaving a user staring at a spinner.
- **Retry with backoff** on transient failures and rate-limit responses, rather than failing the whole request on the first blip — wait briefly, retry, and increase that wait on each subsequent failure, so a short-lived provider hiccup doesn't become a hard user-facing error.
- Treat a **rate-limit error** as an expected, handled case, not an exception path you bolted on as an afterthought — any application calling these APIs at real traffic volumes will hit them eventually.

If you have the companion backend-failure-scenarios playbook, its retry/backoff and circuit-breaker patterns apply here directly — an LLM provider endpoint is just one more downstream dependency that can fail, and deserves exactly the same resilience treatment as any other external service your backend depends on.

## Quick recap

- **Shared mental model** — every provider boils down to an API key, an endpoint, a model name, a messages array, and a response with usage metadata; learn this shape once and every provider becomes a variation on it.
- **OpenAI (`ChatOpenAI`)** — the baseline chat-model call: `ChatOpenAI(model="gpt-4o")`, `.invoke(...)`, piped through `ChatPromptTemplate` — seen directly in `1.1.1-GettingStarted.ipynb` and `1.1.2-Simpleapp.ipynb`.
- **`.env` + `python-dotenv`** — the pattern your whole repo already uses to keep API keys out of source code; `load_dotenv()` plus `os.getenv(...)`.
- **Azure OpenAI (`AzureChatOpenAI`, illustrative)** — same GPT models as OpenAI, but hosted in your own Azure subscription for compliance/data-residency/SLA reasons; requires `azure_endpoint`, `azure_deployment` (not a plain model name), and `api_version`, often paired with Azure AD auth.
- **Groq (`ChatGroq`)** — an inference provider, not a model creator; runs open-weight models (including the `openai/gpt-oss-120b` model your `mcp_client.py` and `2-modelintegration.ipynb` already use) on custom LPU hardware for very low latency, which matters most in multi-step agentic tool-calling workflows.
- **Ollama (`Ollama`, `OllamaEmbeddings`)** — packages model weights + a local server + sane defaults so you can run models entirely on your own machine, with zero API key and zero cloud dependency; great for private/offline/cheap iteration, limited by your own hardware and by model quality ceiling.
- **`init_chat_model(model=..., model_provider=...)`** — LangChain's provider-agnostic constructor, already used in your `2-modelintegration.ipynb`; lets you write chain logic once and swap OpenAI/Azure/Groq/Ollama/Gemini underneath it with a one-line config change.
- **Comparison table** — cost, latency, privacy, setup complexity, and best-fit use case differ sharply across OpenAI/Azure, Groq, Ollama, and Hugging Face's Inference API; picking the right one is a tradeoff decision, not a default.
- **Secrets management** — `.env` + `load_dotenv()` for local development; a real secrets manager (Azure Key Vault, AWS Secrets Manager) once code leaves your laptop, covered fully in Chapter 17.
- **Rate limits, retries, timeouts** — every LLM API call is a network call first; set timeouts, retry rate-limited/transient failures with backoff, and treat 429s as an expected case to handle, not an edge case to ignore.
