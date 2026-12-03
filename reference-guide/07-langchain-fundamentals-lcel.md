# LangChain Fundamentals & LCEL

## Where this fits in your GenAI journey

Chapter 6 ended on one point worth restating: LangChain gives you a unified interface across providers, so swapping `ChatOpenAI` for `ChatGroq` or `init_chat_model(..., model_provider="groq")` is a one-line change rather than a rewrite. That unified interface is not an accident — it's a side effect of a much bigger idea LangChain is built around: every piece of an LLM application (prompts, models, parsers, retrievers, memory, tools) is modeled as the *same kind* of object, so they can all be snapped together the same way. This chapter is about that idea — the `Runnable` interface, the `|` pipe operator, and LCEL (LangChain Expression Language) — using the chains you've already built in `4 - langchain/1.1-openai/1.1.2-Simpleapp.ipynb`, `5- lcel/simplellmLCEL.ipynb`, and the `serve.py`/`client.py` pair as the worked examples.

## 1. What LangChain actually is and the problem it solves

It's tempting to describe LangChain as "a wrapper around the OpenAI API," but that undersells it and points you at the wrong mental model. A thin wrapper just renames `openai.chat.completions.create(...)` to something else. LangChain is solving a different problem: **every real LLM application is a pipeline, not a single call**, and without a framework you end up hand-wiring that pipeline yourself, every time, in every project.

Think about what a genuinely simple feature — "translate this text into French" — actually requires in code, even before you touch retrieval or memory:

1. Build a prompt string from a template and some caller-supplied variables (`language`, `text`), being careful about escaping and formatting.
2. Package that prompt into whatever message shape the provider's API expects (a `messages` array with `role`/`content` keys for a chat model).
3. Make the network call to the provider, with timeouts, retries, and error handling (Chapter 6, section 9).
4. Unwrap the provider's response object to get the actual string you want, discarding token-usage metadata, finish reasons, and whatever else came back.
5. If you need to call a *second* model on the output of the first (summarize, then classify; retrieve, then answer), repeat steps 1–4 and manually thread the output of one call into the input of the next.

None of that is hard in isolation. The problem is that you end up writing nearly identical glue code in every script, notebook, and service that touches an LLM — and the moment you want streaming, or batching, or to swap providers, or to add a retrieval step before the prompt, you're editing that glue by hand in every place it's duplicated.

LangChain's actual job is to give you **standard, composable pieces** for every part of that pipeline — prompt templates, model wrappers, output parsers, retrievers, memory, tools, agents — and a standard way to **snap them together into a pipeline you build once and reuse**. The analogy from the course that holds up well: Unix pipes. `cmd1 | cmd2 | cmd3` works because every Unix command reads from stdin and writes to stdout — the same interface — so any command can feed any other command without custom glue. LangChain does the same thing for LLM workflows: a prompt template, a chat model, and an output parser all expose the same interface, so you can pipe one into the next with the same `|` operator, and swap any piece out without touching the others. That shared interface is the `Runnable` protocol covered in section 3 — it's the mechanism that makes the pipe analogy literally true, not just a metaphor.

## 2. Core building blocks

Before chaining anything together, it's worth naming the three pieces you'll compose in almost every chain in this course. You've already used all three — this section just gives them their formal names.

**Prompt templates — `PromptTemplate` / `ChatPromptTemplate`.** Chapter 4 made the case that hand-writing prompt strings with ad-hoc f-string interpolation doesn't scale — you need parameterized, reusable, testable prompts. `ChatPromptTemplate` is LangChain's answer for chat-style models: it holds a template with `{placeholders}` and produces a proper list of role-tagged messages when invoked. From `serve.py`:

```python
system_template = "Translate the following into {language}:"
prompt_template = ChatPromptTemplate.from_messages([
    ('system', system_template),
    ('user', '{text}')
])
```

Calling `prompt_template.invoke({"language": "French", "text": "Hello"})` (as `simplellmLCEL.ipynb` does) doesn't return a string — it returns a `ChatPromptValue` that renders to proper `SystemMessage`/`HumanMessage` objects:

```python
result = prompt.invoke({"language": "French", "text": "Hello"})
result.to_messages()
# [SystemMessage(content='Trnaslate the following into French:', ...),
#  HumanMessage(content='Hello', ...)]
```

That's the whole point of a template object instead of a string: you supply the variables, LangChain handles turning them into the exact message shape the model expects — the same `role`/`content` structure you built by hand with `SystemMessage`/`HumanMessage` earlier in the same notebook.

**Chat models — `ChatOpenAI`, `ChatGroq`, `init_chat_model(...)`.** This is the piece Chapter 6 covered in depth: a standard `.invoke()` interface over whichever provider you've configured. Nothing new here except that in a chain, the model is just one `Runnable` among several, not the center of the universe.

**Output parsers — `StrOutputParser` and friends.** A raw model response is an `AIMessage` object carrying `.content`, token usage metadata, finish reasons, and provider-specific extras — not the plain string your downstream code usually wants. An output parser's job is to turn that raw response into the shape your code actually needs. The simplest and most common one, used throughout your notebooks, is `StrOutputParser`, which just extracts the text:

```python
from langchain_core.output_parsers import StrOutputParser
parser = StrOutputParser()
parser.invoke(result)   # 'Bonjour Comment ça va? '
```

Other parsers in the ecosystem extract structured JSON, a specific Pydantic model, or a list — the pattern is always "model output in, the shape you actually want out." You'll meet structured-output parsing again when agents need to produce machine-readable arguments (Chapter 9).

## 3. The `Runnable` interface and the pipe operator `|`

Here's the mechanism that makes the Unix-pipe analogy work for real: a `PromptTemplate`, a chat model, an output parser, and (later) a retriever all implement the same interface in LangChain, called `Runnable`. A `Runnable` is anything that exposes a consistent set of methods — most importantly `.invoke(input)` — that takes some input and returns some output. It doesn't matter what the object *is* underneath; if it implements `Runnable`, it can be composed with any other `Runnable` the same way.

The `|` operator is Python operator overloading that LangChain uses to mean "pipe the output of the thing on the left into the thing on the right, and give me back a new `Runnable` representing that whole pipeline." You've already built this exact pattern twice in your repo. From `simplellmLCEL.ipynb`:

```python
chain = model | parser
chain.invoke(messages)
# 'Bonjour Comment vas-tu? ...'

chain = prompt | model | parser
chain.invoke({"language": "French", "text": "Hello"})
# 'Bonjour '
```

And from `serve.py`, the production version of the same shape:

```python
chain = prompt_template | model | parser
```

What's actually happening when you call `chain.invoke({"language": "French", "text": "Hello"})`:

1. The dict `{"language": "French", "text": "Hello"}` is passed to `prompt_template.invoke(...)`. Its output — a list of rendered chat messages — becomes the input to the next step.
2. That message list is passed to `model.invoke(...)`. Its output — an `AIMessage` object — becomes the input to the next step.
3. That `AIMessage` is passed to `parser.invoke(...)`, which extracts and returns the plain string.

Each `Runnable`'s output type becomes the next `Runnable`'s input type — that's the entire contract. The `|` operator doesn't execute anything itself; it just builds a new `Runnable` object (technically a `RunnableSequence`) that knows to call its components in order and thread outputs into inputs when *you* eventually call `.invoke()` on the whole chain.

You can actually see this composition happening under the hood without reading any LangChain source code — just print a chain built by a helper function instead of the raw `|` operator. `1.1.2-Simpleapp.ipynb` builds a document-answering chain with `create_stuff_documents_chain(llm, prompt)`, and printing it shows you the `Runnable` machinery directly:

```
RunnableBinding(bound=RunnableBinding(bound=RunnableAssign(mapper={
  context: RunnableLambda(format_docs)
}), kwargs={}, config={'run_name': 'format_inputs'}, config_factories=[])
| ChatPromptTemplate(...)
| ...
```

That's not special internal magic — `RunnableLambda` is just "wrap a plain Python function so it behaves like a `Runnable`," `RunnableAssign` is "add a new key to the input dict by running a `Runnable` and keeping the rest," and `RunnableBinding` is "a `Runnable` with some fixed configuration baked in." Every helper function LangChain ships (`create_stuff_documents_chain`, `create_retrieval_chain`, and so on) is doing exactly the same `|`-composition you do by hand — it's just assembling more `Runnable` pieces than a two- or three-line chain, and for more intricate purposes.

## 4. LCEL: the piping syntax, formalized

**LCEL (LangChain Expression Language)** is the name for exactly the `prompt | model | parser` style of composition you've been writing — a **declarative** way to describe a chain. "Declarative" here means you describe *what* the pipeline consists of (these components, in this order) rather than *how* to execute it step by step (call this function, store the result in a variable, pass that variable to the next function, handle the control flow yourself). That distinction is the whole reason LCEL earns you several capabilities for free, with zero extra code:

- **Streaming support.** Because every component in the chain implements the same `Runnable` protocol, LangChain can walk the chain and figure out how to stream through it — pulling partial output from the model as it's generated and feeding it onward — without you writing any chunk-by-chunk plumbing yourself.
- **Async support.** The same `Runnable` protocol defines async equivalents (`ainvoke`, `astream`, `abatch`) alongside the sync ones. Because the chain is a declared structure rather than a hand-written sequence of blocking calls, LangChain can run it either way without you maintaining two versions of your pipeline logic.
- **Batching.** Running the same chain over a list of inputs — in parallel, up to a concurrency limit — is something LangChain can do generically for *any* LCEL chain, because it already knows the chain's shape.
- **Automatic tracing.** Because the chain is an inspectable object graph rather than opaque imperative code, every step's input and output can be logged automatically to a tracing tool. You've actually already set this up without necessarily registering it as "tracing" — the Langsmith environment variables at the top of `1.1.2-Simpleapp.ipynb`:

```python
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")
```

With those three variables set, every `Runnable` you invoke — every chain built with `|` — gets logged to LangSmith automatically: every intermediate input and output, timing, and token usage, with no instrumentation code added to the chain itself. Chapter 9 covers LangSmith in depth; the point to carry forward now is *why* this works without extra code — the tracer can see every step because LCEL exposes the chain's structure, not just its final result.

Contrast this with the equivalent hand-written imperative version: a function that calls `requests.post(...)` to hit a model API, string-formats a prompt, and returns a parsed string. To add streaming to that function, you'd rewrite it to use a different (streaming) endpoint and manually process a chunked HTTP response. To add batching, you'd write your own loop or thread pool and manage concurrency yourself. To add tracing, you'd manually log inputs and outputs at every call site, and update that logging every time you added a step. Each capability is a separate, bespoke piece of engineering. With LCEL, you get all three because the chain is declared as data (a composed `Runnable`), not buried inside procedural code — the streaming/batching/tracing logic lives once, in LangChain's `Runnable` implementation, instead of being rewritten per chain.

## 5. `RunnablePassthrough` and parallel/dict composition

So far every chain shown has been a straight line: one input flows through each step in sequence. Real applications routinely need something richer — feeding **multiple pieces of input into one prompt template at the same time**. The clearest example in your repo is retrieval-augmented generation: a prompt needs both the user's original `question` *and* the retrieved `context`, and those two things come from different places (the question is just passed through unchanged; the context comes from running the question through a retriever first).

`1.1.2-Simpleapp.ipynb` builds exactly this with `create_retrieval_chain(retriever, document_chain)`, and printing the result shows the dict-based composition directly:

```
RunnableAssign(mapper={
  context: RunnableBinding(bound=RunnableLambda(lambda x: x['input'])
           | VectorStoreRetriever(...), ...)
})
| RunnableAssign(mapper={ ... })
```

Read that as: take the input dict, add a `context` key to it by running the `input` field through the retriever, then (in the next `RunnableAssign`) use the growing dict to build the final answer. That's LCEL's **parallel/dict composition** pattern — instead of `a | b | c` being a straight line, one step in the chain can be a dictionary of `Runnable`s, each one computing a different key of the output dict from the same input, all conceptually "in parallel."

`RunnablePassthrough` is the piece that makes this pattern clean to write by hand: it's a `Runnable` that does nothing to its input except pass it straight through unchanged — useful specifically for the "question" side of a context/question dict, where you want the original input preserved as-is while a *different* branch of the dict (the "context" side) transforms it through a retriever. Written explicitly, the shape looks like this:

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)
```

Read left to right: run the input through two things in parallel — `retriever | format_docs` to produce the `context` key, and `RunnablePassthrough()` to copy the original input straight into the `question` key — merge both into one dict, and pipe that merged dict into the prompt template (which has `{context}` and `{question}` placeholders), then the model, then the parser. This is precisely the backbone of the DocuQuery project you'll build in full in Chapter 12 — worth having the shape in your head now, because it's the same "multiple inputs, one prompt" pattern you'll reach for constantly in retrieval-augmented pipelines, not a Chapter 12–specific trick.

## 6. Streaming

Because a chain built with `|` is itself a `Runnable`, it supports `.stream()` the same way a bare chat model does — this is the "streaming for free" promise from section 4 made concrete. Instead of blocking until the entire response is generated and returning it all at once (what `.invoke()` does), `.stream()` returns an iterator that yields output chunks as they're produced, which you can loop over and display incrementally. `2-modelintegration.ipynb` shows this on a model directly:

```python
for chunk in model.stream("Write me a 200 words paragraph on Artificial Intelligence"):
    print(chunk.text, end=" ", flush=True)
```

The same call works identically on a full `prompt | model | parser` chain — `chain.stream(...)` instead of `chain.invoke(...)` — and LangChain threads the streaming chunks through every step of the pipeline that supports it, rather than waiting for the model step to fully finish before the parser step even starts. This matters for user experience in exactly the way the notebook's own markdown says it does: a user watching tokens appear incrementally, word by word, perceives a fast, responsive application — even if the *total* time to generate the full answer is identical to the blocking `.invoke()` call. Waiting silently for ten seconds and then dumping a whole paragraph on screen feels slow; watching that same paragraph type itself out over ten seconds feels fast. Every chat UI you've used (ChatGPT, Claude's own interface) relies on exactly this mechanism.

## 7. Batching

`.batch()` is the flip side: instead of streaming *one* input's output progressively, you have *several independent inputs* and want all of them processed efficiently rather than one at a time in a loop. `2-modelintegration.ipynb` shows this directly:

```python
responses = model.batch([
    "Why do parrots have colorful feathers?",
    "How do airplanes fly?",
    "What is quantum computing?"
])
```

and with explicit concurrency control:

```python
model.batch(
    ["Why do parrots have colorful feathers?",
     "How do airplanes fly?",
     "What is quantum computing?"],
    config={'max_concurrency': 5}
)
```

Calling these three prompts in a plain Python `for` loop would run them strictly one after another, paying the full network round-trip latency three times in sequence. `.batch()` issues them concurrently (up to `max_concurrency`), so the total wall-clock time is closer to the slowest single call than to the sum of all three. As with streaming, this works on a full LCEL chain exactly as it does on a bare model — `chain.batch([...])` runs the same `prompt | model | parser` pipeline over every input in the list, concurrently, with no extra code required to get that concurrency.

## 8. LangServe: deploying a chain as an API

Everything so far has lived inside a notebook. `5- lcel/serve.py` and `5- lcel/client.py` show the other half of the picture: taking an LCEL chain and exposing it as a real HTTP API that a separate frontend can call. This is a genuinely complete, working end-to-end example already sitting in your repo, so it's worth walking through in full.

**The server — `serve.py`.** Strip away the imports and this is the entire app:

```python
model = ChatGroq(model="allam-2-7b", groq_api_key=groq_api_key)

system_template = "Translate the following into {language}:"
prompt_template = ChatPromptTemplate.from_messages([
    ('system', system_template),
    ('user', '{text}')
])

parser = StrOutputParser()
chain = prompt_template | model | parser

app = FastAPI(title="Langchain Server", version="1.0",
              description="A simple API server using Langchain runnable interfaces")

add_routes(app, chain, path="/chain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
```

Notice what's *not* here: no hand-written FastAPI route function, no manual request-body parsing, no manual call to `chain.invoke(...)` inside an endpoint handler. `add_routes(app, chain, path="/chain")` is LangServe's single call that inspects the `chain` `Runnable` and generates a full set of REST endpoints for it automatically, mounted under `/chain`:

- **`POST /chain/invoke`** — runs `chain.invoke(...)` on the request body's input and returns the result as JSON. This is the one `client.py` calls.
- **`POST /chain/stream`** — runs `chain.stream(...)` and streams the response back chunk by chunk (typically as server-sent events), so a frontend can render tokens incrementally exactly as in section 6, but now over HTTP instead of in-process.
- **`POST /chain/batch`** — runs `chain.batch(...)` over a list of inputs in one request.
- **An auto-generated playground UI**, served at `/chain/playground/`, where you can type inputs and test the chain directly in a browser with no client code at all — useful for manually sanity-checking a deployed chain before wiring up a real frontend.

Every one of these endpoints exists *because* `chain` is a `Runnable` with `.invoke()`, `.stream()`, and `.batch()` already implemented — LangServe's job is purely to expose those existing methods over HTTP, not to reimplement chain execution. That's the same "you get capabilities for free because of the shared interface" theme from section 4, just now visible at the API layer instead of the Python layer.

**The client — `client.py`.** This is a small Streamlit frontend that talks to the server over plain HTTP, with no LangChain import at all on this side:

```python
def get_groq_response(input_text):
    json_body = {
        "input": {
            "language": "French",
            "text": input_text
        },
        "config": {},
        "kwargs": {}
    }
    response = requests.post("http://127.0.0.1:8000/chain/invoke", json=json_body)
    data = response.json()
    return data.get("output", data)

st.title("LLM Application Using LCEL")
input_text = st.text_input("Enter the text you want to convert to French")

if input_text:
    st.write(get_groq_response(input_text))
```

The request body's shape — `{"input": {...}, "config": {}, "kwargs": {}}` — is LangServe's standard envelope for every `/invoke` call it generates, regardless of which chain is mounted at that path:

- **`input`** is whatever dict the chain's first step actually expects. Here that's `{"language": ..., "text": ...}`, because the chain starts with `prompt_template`, and `prompt_template` was built with `{language}` and `{text}` placeholders — the API's input contract is a direct, mechanical consequence of the prompt template's variables, not something hand-documented separately.
- **`config`** carries LangChain runtime configuration for this call (things like tags, run names, or callback configuration) — left empty here because none is needed.
- **`kwargs`** carries any additional keyword arguments the chain's invocation might accept — also empty here.

The response comes back as JSON with an `output` key holding whatever the chain's last step (the `StrOutputParser`) produced — a plain string. `client.py`'s `data.get("output", data)` reads that key, falling back to the raw response if the shape is ever unexpected. The upshot: a Streamlit app, a curl command, a mobile app, or a completely different backend service could all call this same `/chain/invoke` endpoint with the same JSON shape, with zero knowledge that LangChain or LCEL is involved on the other side — which is exactly the point of exposing a chain as a REST API instead of leaving it as Python-only logic.

## 9. An honest callout: LangServe is the older deployment story

It's worth being direct about where LangServe sits in the ecosystem today: it belongs to the **older** LangChain deployment approach, built specifically around exposing a single LCEL `Runnable` as a REST API. Newer LangChain versions increasingly favor **LangGraph**-based deployment patterns instead — built around graphs of nodes with explicit state, conditional edges, and loops, deployed through LangGraph's own serving infrastructure rather than `add_routes`. Chapter 9 covers this shift in depth, including why agentic workloads outgrow the single-chain model LangServe was designed for.

That doesn't make this section's content obsolete, and here's why it's still worth having built deeply: LCEL and the `Runnable` interface aren't LangServe-specific — they're the foundational abstraction underneath *everything* in the LangChain ecosystem, including LangGraph. A LangGraph node frequently *is* an LCEL chain internally; the graph layer adds control flow (branching, looping, retries) around pieces that are still built the same `prompt | model | parser` way. Learning `Runnable`/LCEL now isn't "the old way that gets replaced later" — it's the substrate that the newer tooling is built on top of, not instead of.

## 10. When an LCEL chain is enough, and when you need more

Every example in this chapter — translation, document QA, retrieval-augmented generation — shares a property: the sequence of steps is **fixed and known in advance**. Input comes in, flows through the same steps in the same order every time, and a result comes out. That's exactly what LCEL is built for, and it's an excellent fit whenever your pipeline is:

- **Simple and linear** — prompt → model → parser, or retriever → prompt → model → parser, with no branching.
- **Deterministic in structure** — the *steps* are always the same, even though the *content* flowing through them changes per call.

What LCEL chains structurally cannot express is a pipeline where the next step depends on a decision made *during* execution — not just different data flowing through the same fixed steps. That includes:

- **Loops** — "keep retrieving and re-querying until the answer is good enough," where the number of iterations isn't known ahead of time.
- **Conditional branching** — "if the user's question needs a web search, do that; otherwise answer directly," where which path runs depends on evaluating something mid-pipeline.
- **Retries with changed behavior** — not just "retry the same call on failure" (that's a resilience concern, covered in Chapter 6, section 9) but "if the first attempt's output fails validation, change the prompt and try again."
- **An agent deciding its own next step** — the model itself choosing which tool to call, whether to call another tool after seeing the first result, or when it's done — a dynamic control flow driven by the model's own output rather than written in advance by you.

You've actually already seen the tell for this boundary in your own repo. `1-langchainintro.ipynb` builds an agent with `create_agent(model=model, tools=[get_weather], system_prompt=...)`, and printing the result shows:

```
<langgraph.graph.state.CompiledStateGraph object at 0x...>
```

Not a `RunnableSequence`. Not a chain built with `|`. A **compiled graph** — because the moment you need "the model decides whether to call a tool, and then decides whether to call another one, in a loop, until it decides it's done," you've left straight-line pipeline territory and need the branching/looping machinery LangGraph provides. That's precisely why LangChain's own `create_agent` reaches for a graph under the hood rather than an LCEL chain, and it's the dividing line to carry into Chapters 8 and 9: reach for LCEL when the shape of your pipeline is fixed; reach for LangGraph or the Agents API when the shape of the work itself needs to be decided as it runs.

## Quick recap

- **LangChain's actual value** — not an API wrapper, but a framework for composing the pieces around an LLM call (prompts, parsers, retrievers, memory, tools) into reusable pipelines, avoiding hand-wired glue code repeated across every script.
- **Core building blocks** — `ChatPromptTemplate` (parameterized prompts, callback to Chapter 4), chat models (`ChatOpenAI`/`ChatGroq`/`init_chat_model`, callback to Chapter 6), and output parsers (`StrOutputParser` and others) that turn raw model output into the shape your code needs.
- **`Runnable` interface** — the common protocol (`.invoke()`, `.stream()`, `.batch()`, async equivalents) implemented by prompts, models, parsers, and retrievers alike; it's what makes the `|` pipe operator possible.
- **`|` pipe operator** — chains `Runnable`s together (`prompt_template | model | parser` in `serve.py`); each step's output becomes the next step's input, with no manual glue code.
- **LCEL (LangChain Expression Language)** — the declarative composition syntax itself; buys streaming, async, batching, and automatic tracing for free because the chain is an inspectable structure, not opaque imperative code — foreshadowing LangSmith in Chapter 9.
- **`RunnablePassthrough` / dict composition** — feeds multiple inputs (e.g., retrieved `context` plus the original `question`) into one prompt template simultaneously; the backbone pattern behind `create_retrieval_chain` now and the full DocuQuery RAG pipeline in Chapter 12.
- **Streaming (`.stream()`)** — yields output chunks as they're generated instead of blocking for the full response; improves perceived responsiveness for users, same mechanism whether called on a bare model or a full chain.
- **Batching (`.batch()`)** — runs the same chain over multiple independent inputs concurrently, with optional `max_concurrency`, instead of looping and paying full latency per call.
- **LangServe (`add_routes`)** — turns any LCEL chain into a REST API with zero route-handling code: auto-generated `/invoke`, `/stream`, `/batch` endpoints plus a playground UI, all because the chain already implements `Runnable`; `client.py` shows a frontend calling it with the `{"input", "config", "kwargs"}` JSON envelope.
- **LangServe vs. LangGraph deployment** — LangServe is the older, chain-centric deployment story; newer LangChain favors LangGraph-based serving (Chapter 9), but LCEL and `Runnable` remain the foundation either approach is built on.
- **When LCEL is enough** — simple, linear, deterministic pipelines (translation, basic RAG); anything needing loops, conditional branching, adaptive retries, or an agent deciding its own next step needs LangGraph or the Agents API instead (Chapters 8–9), as seen directly in `create_agent`'s `CompiledStateGraph` output in `1-langchainintro.ipynb`.
