# RAG Architecture End-to-End

## Where this fits in your GenAI journey

Chapter 10 taught you how embeddings turn text into vectors and how vector databases store and search them. Chapter 11 taught you how chunking breaks large documents into retrieval-sized pieces before they're embedded. This chapter puts those two pieces together into a complete, running system: Retrieval-Augmented Generation (RAG). Rather than inventing a new toy example, this chapter is built entirely around your own working project — `DocuQuery.py` — and walks through every line of it, because that file already contains a complete, correct, minimal RAG pipeline, and the fastest way to really understand RAG is to understand *exactly* why every line of a real one exists.

## 1. What RAG actually is, stated precisely

An LLM's knowledge comes from pretraining (chapter 3): it was shown an enormous amount of text once, learned statistical patterns from it, and then that knowledge was frozen. Two consequences follow directly from "frozen at training time":

- The model has **no knowledge of your private documents** — your company's security policy, your internal wiki, a contract you signed last week — because none of that was in its training data.
- When asked something it doesn't actually know, the model doesn't reliably say "I don't know." It generates the statistically most plausible-sounding continuation of the prompt, which can be a confident, fluent, completely fabricated answer. This is hallucination, and it's not a bug the model is trying to avoid — it's generating text the same way whether it's right or making something up, and nothing in that process is forcing truthfulness.

**Retrieval-Augmented Generation (RAG)** solves this by changing *where* the model gets its facts from, at query time, instead of trying to change what the model memorized. Instead of asking the frozen model to answer from memory alone, you:

1. **Retrieve** the specific pieces of your own documents that are relevant to the question being asked, right now, from a store you control.
2. **Augment** the prompt by injecting that retrieved text as context alongside the question.
3. **Generate** the answer, instructed to rely on that injected context rather than (or in addition to) whatever it memorized.

The standard analogy, and it's exact: a raw LLM answering from pretrained knowledge alone is a student taking a **closed-book exam** — whatever they didn't memorize, they have to guess at, and a confident wrong guess looks the same as a confident right one. RAG is an **open-book exam** — the student (the LLM) is handed the relevant pages of the textbook (your retrieved chunks) right before answering, and is told to answer from those pages. The model is still doing the reasoning and the writing; it's no longer doing the remembering. That distinction — outsourcing memory, not reasoning — is the entire idea of RAG.

This also explains why RAG is often cheaper and more practical than fine-tuning for the "the model doesn't know about X" problem: fine-tuning bakes new facts into the model's weights (expensive, slow, and the facts go stale the moment your documents change again); RAG just means updating what's in the vector store, which is the exact mechanism DocuQuery uses — re-index a changed document, and the next query automatically sees the new version. No retraining.

## 2. The two phases of a RAG system

Every RAG system — DocuQuery included — splits cleanly into two phases that run at completely different times and have completely different cost/latency profiles. Confusing them is the single most common source of confusion for people new to RAG, so keep this distinction sharp:

**Phase A — Indexing (offline, done ahead of time, once per document):**
Load the document → chunk it → embed each chunk → store the embeddings in a vector database. This can take seconds to minutes depending on document size, and it happens *before* any user ever asks a question. You pay this cost once per document, not once per query.

**Phase B — Query (online, done live, once per user question):**
Embed the user's question → use that embedding to search the vector database for similar chunks → assemble a prompt containing the question plus the retrieved chunks → send it to the LLM → return the generated answer. This has to be fast (seconds) because a real user is waiting on it.

Mapped directly onto DocuQuery's actual functions:

| Phase | DocuQuery code | What runs |
|---|---|---|
| A — Indexing | `load_and_split(file_path)` then `create_vector_store(chunks)` | Runs once, in `__main__`, before any question is asked |
| B — Query | `retriever = vector_db.as_retriever(...)`, `rag_chain = build_rag_chain(retriever)`, `rag_chain.invoke(query)` | Runs once per question |

In DocuQuery's `__main__` block, this split is visible directly in the order of operations:

```python
chunks=load_and_split(sample_file)      # Phase A: load + chunk
vector_db=create_vector_store(chunks)   # Phase A: embed + store

retriever=vector_db.as_retriever(search_kwargs={"k":2})   # Phase B begins
rag_chain=build_rag_chain(retriever)
response=rag_chain.invoke(query)        # Phase B: the actual live query
```

In a real deployed system, Phase A would run as a background ingestion job (triggered whenever a document is uploaded) and Phase B would run inside a web request handler every time a user asks a question. DocuQuery's script runs both back-to-back for demonstration, but architecturally they are separate concerns, and in a production version of this project you'd likely split them into two separate services or at least two separate entry points.

## 3. The indexing phase, in full

### Loader selection by file extension

```python
def load_and_split(file_path:str):
    if(file_path.endswith(".pdf")):
        loader=PyPDFLoader(file_path)
    else:
        loader=TextLoader(file_path)
    docs=loader.load()
```

This is a deliberately simple but real pattern for a "multi-document" system: different file types need different loaders because they have different internal structure (a PDF has pages, fonts, and layout to parse; a plain text file is just bytes). `PyPDFLoader` knows how to extract text page-by-page from a PDF and will tag each resulting `Document` with page-number metadata as it does so. `TextLoader` just reads the raw text. Both loaders return the same thing — a list of LangChain `Document` objects, each with `.page_content` (the text) and `.metadata` (a dict) — so everything downstream (the splitter, the embedder, the vector store) can treat a PDF and a `.txt` file identically from this point on. This is the practical payoff of LangChain's loader abstraction: you write one pipeline, and swap the loader at the front based on file type.

### Chunking (callback to chapter 11 — not re-explained here)

```python
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n","\n"," ",""]
)
return splitter.split_documents(docs)
```

Chapter 11 covered why recursive character splitting, chunk size, and overlap matter. The only thing worth noting here is the connection forward: these exact chunks are what get embedded in the next step, and they're what a retrieved "result" *is* at query time — when the system later says "here's the relevant context," it is literally handing back one or more of these exact 1000-character (give or take) windows, with 200 characters of overlap between consecutive ones so a sentence that straddles a chunk boundary isn't lost from both sides.

### Embedding model choice

```python
embedding=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device":"cpu"}
)
```

Chapter 10 covered what embeddings are and how similarity search works; what's worth calling out here is *why this specific model* is a sensible real-world default. `all-MiniLM-L6-v2` is a small (≈22M parameter) sentence-embedding model that runs comfortably on CPU with no GPU required, downloads once from Hugging Face and then runs fully locally and for free, and produces 384-dimensional embeddings that are good enough for everyday semantic search over general documents. It is not the most accurate embedding model available (larger models score higher on retrieval benchmarks), but for a personal or small-business project where you want zero inference cost and no dependency on an external embeddings API, it's close to the best ratio of "quality per dollar and per second" you can get. This is exactly the kind of pragmatic trade-off a backend engineer should notice and be able to justify, not just copy.

### Vector store: Chroma with cosine similarity

```python
def create_vector_store(chunks,db_dir="./chroma_rag_db"):
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=db_dir,
        collection_metadata={"hnsw:space":"cosine"}
    )
    return vector_store
```

`Chroma.from_documents` does three things in one call: it runs the embedding model over every chunk, builds an index over the resulting vectors, and writes that index to disk at `persist_directory`. That last part matters: because `persist_directory="./chroma_rag_db"` is set, the index survives after the Python process exits — the next run can reopen the same `chroma_rag_db` folder instead of re-embedding everything from scratch. That's why DocuQuery's `chroma_rag_db` directory exists on disk with `.bin` files and a `chroma.sqlite3` inside it; that's the actual persisted index from a prior run.

`collection_metadata={"hnsw:space":"cosine"}` configures the underlying HNSW (Hierarchical Navigable Small World) index — the data structure Chroma uses internally for fast approximate nearest-neighbor search — to use **cosine similarity** as its distance function, rather than Chroma's other options (like raw Euclidean/L2 distance). Cosine similarity measures the angle between two vectors rather than their magnitude, which is the standard, almost-always-correct choice for text embeddings, because what matters for "are these two chunks about the same thing" is the *direction* the embedding points in, not how long the vector happens to be.

Put together, this is a genuinely practical, mostly-free stack for a real project: a small CPU-only embedding model plus a free, local, persistent vector database, with no paid API calls anywhere in the indexing phase. The only cost in the entire system is the LLM call at query time.

## 4. The retriever abstraction

```python
retriever=vector_db.as_retriever(search_kwargs={"k":2})
```

`as_retriever()` wraps the vector store in LangChain's standard `Retriever` interface — an object with a single job: take a text query in, return a list of relevant `Document` chunks out, hiding the embedding-and-search mechanics behind that one call. This is also what makes the retriever composable inside an LCEL chain (section 7) exactly like any other Runnable.

`search_kwargs={"k":2}` sets `k`, the number of chunks returned per query, to 2. This is the retrieval-time equivalent of the chunk-size trade-off from chapter 11, just one level up the pipeline:

- **`k` too small** — you risk the answer actually depending on a fact that lives in chunk 3, 4, or 5 of the ranked results, but the retriever only handed the model the top 2, so that fact never reaches the prompt. The model then correctly (per its instructions) says the information isn't in the context, even though it genuinely exists somewhere in your documents — a retrieval miss masquerading as "the document doesn't say."
- **`k` too large** — every chunk included in the prompt costs tokens (money, and the model's limited context window) and, more subtly, dilutes the signal: if 2 of your 10 retrieved chunks are genuinely relevant and 8 are tangential, the model has to do more work to find the needle, and weaker models can get distracted or blend information from an irrelevant chunk into the answer.

For DocuQuery's demo — a single short policy document — `k=2` is plenty, because the whole document only produces a handful of chunks in the first place. For a real multi-document knowledge base with hundreds of chunks, `k` becomes a genuine tuning parameter you'd set based on how much detail your typical question needs and how much context budget your LLM call can afford.

## 5. Source-attribution formatting

```python
def format_docs_with_sources(docs):
    formatted=[]
    for doc in docs:
        source=doc.metadata.get("source","Unknown")
        page=doc.metadata.get("page",0)
        formatted.append(f"\n{doc.page_content}")
    return "\n\n----\n\n".join(formatted)
```

This function takes the list of `Document` objects the retriever returns and turns them into a single string suitable for dropping into the prompt's `{context}` placeholder. Two things to notice precisely:

First, **what the metadata lookup is for.** Every `Document` object produced by the loaders carries a `metadata` dict alongside its text — `PyPDFLoader` populates `source` (the file path) and `page` (the page number) automatically; `TextLoader` populates `source`. `format_docs_with_sources` pulls both of those out with `.get(..., default)`, so the function degrades gracefully (`"Unknown"` / `0`) even for a loader that didn't set one of them, rather than crashing on a missing key. This is worth noting as a loose end in the current code: `source` and `page` are extracted into local variables but never actually interpolated into the formatted string — only `doc.page_content` is appended. A tightened version that actually surfaces that metadata to the model would look like `f"\n[Source: {source}, Page: {page}]\n{doc.page_content}"`. As written, citation currently works because the chunk text itself names "Company Security Policy Section 4.2," not because the function injects file/page metadata — a detail worth fixing if you extend this project, since once you have multiple documents with similar wording, metadata-based attribution becomes the only reliable way to tell the model exactly which document and page a fact came from.

Second, **why the separator matters.** Each chunk is joined with `"\n\n----\n\n"` — a clear visual divider — rather than being concatenated with nothing in between. If you just mashed `k=2` chunks together into one unbroken blob of text, the model would have to guess where one retrieved passage ends and the next begins; with unrelated chunks (from different pages or even different documents in a multi-doc setup), text that happens to end mid-sentence in chunk 1 and begin mid-sentence in chunk 2 could visually read as one continuous (and misleading) passage. An explicit, consistent separator is a small formatting choice that measurably helps an LLM parse structure in exactly the same way whitespace and punctuation help a human reader — it's cheap to add and meaningfully reduces a specific class of confusion.

## 6. The grounding system prompt, dissected line by line

This is the part of DocuQuery that does the actual anti-hallucination work. Here is the system prompt exactly as written in the code:

```python
system_prompt=(
    "You are an enterprise knowledge assistant."
    "Answer the question using ONLY the provided context"
    "If the answer cannot be deduced from the context, explicitly state:"
    "'Information not found in the context'"
    "Always cite the source/page reference given in the context.\n"
    "Context:\n{context}"
)
```

(Note: because these are adjacent string literals with no explicit space between most of them, Python concatenates them into one run-on sentence with missing spaces and periods at build time — a minor cosmetic bug worth fixing with explicit `" "` joins or a multi-line f-string, but it doesn't change the instructions the model receives in substance.) Take each instruction in turn:

**"Answer the question using ONLY the provided context."**
This is the core grounding instruction. Without it, the model is free to blend retrieved context with whatever it memorized during pretraining — and pretrained knowledge can be outdated, generic, or simply about a *different* company's policy that happens to sound similar. "ONLY the provided context" tells the model: the retrieved chunks are the complete universe of facts it's allowed to draw on for this answer. This is what makes the system's answers specific to *your* documents rather than generically plausible-sounding.

**"If the answer cannot be deduced from the context, explicitly state: 'Information not found in the context'."**
This is the single most important line in the entire prompt, and it's worth being precise about why. A language model generates text by predicting a plausible continuation — it has no built-in notion of "I don't actually know this." Left unconstrained, when asked something the context doesn't cover, the model's most "plausible-sounding continuation" is very often a confident, fabricated answer, because confidently answering is what most of its training data looks like (text on the internet rarely says "I don't know" in the middle of an answer — it just answers). This instruction explicitly gives the model a scripted, approved way to admit the context doesn't contain the answer, instead of forcing it to produce *something*. It converts "give your best guess no matter what" into "it is an acceptable, correct response to say you don't know" — which is exactly the behavior you want from a system answering questions about compliance documents, security policies, or contracts, where a wrong confident answer is far worse than an honest "not found."

**"Always cite the source/page reference given in the context."**
This is the traceability instruction, and it matters most for exactly the domain DocuQuery is aimed at (enterprise knowledge / compliance): in a regulated or audited setting, "the AI told me so" is never an acceptable answer on its own — a human needs to be able to go open the actual document, at the actual page, and verify the claim themselves. Requiring a citation turns the system's output from an opaque assertion into a *pointer back to verifiable source material*, which is the difference between a tool a compliance team can actually trust and one they can't. (As noted in section 5, the current `format_docs_with_sources` doesn't explicitly inject `source`/`page` strings into the context block, so this instruction currently works only to the extent the document's own text names itself — tightening that formatting function is the natural next step to make citation reliable across documents that don't self-reference this clearly.)

Taken together, these three instructions form a complete answer policy: *ground your answer, admit when you can't, and always point back to where it came from.* That's not a generic "be helpful" instruction — it's a specific, enforceable contract between the application and the model, and it's the actual mechanism (not the retrieval step alone) that makes the system trustworthy.

## 7. The full LCEL chain, assembled

This is the exact chain DocuQuery builds, and it's worth reading character by character as a direct callback to chapter 7's LCEL / Runnable concepts:

```python
chain=(
    {"context":retriever 
    | format_docs_with_sources,
    "question":RunnablePassthrough()  
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

Read it from the inside out, then left to right:

- `{"context": ..., "question": ...}` — a plain Python dict whose values are Runnables. When LangChain sees a dict used this way inside a chain, it treats it as a **parallel Runnable**: the *same single input* (here, the raw query string) is fed into every value in the dict, all of them running independently off that one input, and the dict that comes back out has the same keys but with each value replaced by that branch's output.
- `"context": retriever | format_docs_with_sources` — one branch of that parallel map. The raw question string goes into `retriever` (which embeds it and does the similarity search — section 4), producing a list of `Document` chunks; that list is piped (`|`) straight into `format_docs_with_sources` (section 5), which turns it into the single joined context string. So this branch's output is: `context = "<joined, separator-delimited chunk text>"`.
- `"question": RunnablePassthrough()` — the other branch. `RunnablePassthrough()` is a Runnable whose entire job is to return its input completely unchanged. Since the dict's input was the raw question string, this branch's output is simply that same question string, untouched.
- Put together, the dict step takes in one string (the question) and produces `{"context": "<retrieved, formatted text>", "question": "<the original question>"}` — the embedding/retrieval work and the "keep the question around unmodified" work both happen off the exact same input, in parallel, with no manual wiring.
- `| prompt` — that dict flows into `ChatPromptTemplate.from_messages([("system", system_prompt), ("user", "{question}")])`. The template has exactly two placeholders, `{context}` (inside the system message, as covered in section 6) and `{question}` (inside the user message), and the dict's two keys slot directly into them by name. The output of this step is a fully-formed list of chat messages — a system message with the grounding instructions and the retrieved context baked in, and a user message containing the question.
- `| llm` — those messages are sent to `ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)`. The low temperature (0.1, versus something like 0.7–1.0 for creative tasks) is itself a grounding choice — it biases the model toward its highest-probability, most literal continuation of the prompt rather than more varied/creative phrasing, which is exactly what you want for "answer factually from this context," not for storytelling.
- `| StrOutputParser()` — the LLM's raw output is a structured message object (with role, content, metadata, token usage, etc.); `StrOutputParser()` extracts just the plain text content string out of that object, which is what you actually want returned from `rag_chain.invoke(...)`.

So `rag_chain.invoke(query)` — a single call with a single string argument — silently triggers: embed the question, search the vector store, format the results with separators, fill both prompt placeholders, call the LLM, and unwrap the response to plain text. That entire pipeline is legible in five lines of LCEL precisely because each `|` is "take the Runnable on the left's output and feed it as input to the Runnable on the right" and the dict syntax is "run all of these Runnables in parallel off the same input." Nothing here is magic — it's the same Runnable composition rules from chapter 7, just applied to real retrieval and real generation steps instead of toy examples.

## 8. Running it end to end

The `__main__` block is the whole system wired together and actually executed:

```python
sample_file="sample_policy.txt"
with open(sample_file,"w") as f:
   f.write(
        "Company Security Policy Section 4.2:\n"
        "All cloud microservices communicating across VPC boundaries must authenticate via mutual TLS (mTLS) "
        "and sign request payloads using RS256 JWT tokens issued by the internal Key Vault.\n"
        "Token expiration must not exceed 15 minutes."
    )
chunks=load_and_split(sample_file)
vector_db=create_vector_store(chunks)

retriever=vector_db.as_retriever(search_kwargs={"k":2})
rag_chain=build_rag_chain(retriever)

query="what is the maximum token expiration permitted for cross-vpc microservices?"
response=rag_chain.invoke(query)
print(f"response: {response}")
```

Walking it in order: a short synthetic policy document is written to disk (this is the "private, specific, not-in-any-LLM's-training-data" document the whole exercise depends on — no public LLM was ever trained on the text "Company Security Policy Section 4.2" from this exact file). It's then loaded and chunked (Phase A), embedded and indexed into Chroma (still Phase A), wrapped in a `k=2` retriever, and wired into the full LCEL chain (Phase B setup). Finally, the actual question — "what is the maximum token expiration permitted for cross-vpc microservices?" — is sent through `rag_chain.invoke(query)`.

The real captured output, from `response.txt`, is:

```
response: The maximum token expiration allowed for cross‑VPC microservices is **15 minutes**【Company Security Policy Section 4.2】.
```

This is exactly the policy stack doing its job: the retriever found the one chunk containing "Token expiration must not exceed 15 minutes," the model was grounded strictly to that context, it answered with the specific number (15 minutes) rather than a vague generality, and it cited the section the fact came from — all three instructions from section 6 visibly satisfied in one short answer.

Now contrast this explicitly with what a **raw LLM with no RAG** — just the question, no retrieved context — would do with the exact same question. There are only two honest possibilities, and both make the case for RAG:

1. **It hallucinates a plausible-sounding but wrong number.** Token-expiration policies for mTLS/JWT setups are a real, commonly-discussed topic in security literature, so a model has plenty of generic training data to draw a *plausible* answer from — something like "typically 5 to 60 minutes" or a specific but made-up number like "30 minutes." It would sound just as confident as the grounded answer above, and there would be no way to tell, from the response alone, that it was fabricated.
2. **It correctly says it has no way to know.** A well-calibrated model might instead answer "I don't have access to your company's specific security policy, so I can't tell you the exact limit" — which is honest, but useless: the user asked a question that has a specific, correct, documented answer, and a raw LLM structurally cannot retrieve it no matter how well it's prompted, because the fact simply never existed in its training data.

Either way, the comparison demonstrates precisely why RAG matters for this use case: the fact "15 minutes, per Section 4.2" only exists in one place — your organization's own document — and no amount of pretraining, prompting, or model scale changes that. Retrieval is the only mechanism that gets that specific fact into the model's context at all.

## 9. Known limitations of this basic architecture

DocuQuery, as written, is a complete and correct basic RAG system — but it's worth being honest about where "basic" stops and where the next layer of sophistication (chapter 13) begins:

- **Fixed `k` regardless of query complexity.** `k=2` is hardcoded. A simple factual question ("what is the token expiration limit") might only need 1 chunk; a question that genuinely requires synthesizing across several parts of a document might need 5 or more. A fixed `k` is a one-size-fits-all setting applied to every query, simple or complex alike.
- **No re-ranking of retrieved chunks.** The retriever returns chunks ordered purely by embedding-space similarity — how close the question's vector is to each chunk's vector. Similarity and *true relevance to answering the question* are correlated but not identical: a chunk can be semantically similar to the phrasing of a question while another, less lexically similar chunk actually contains the better answer. A re-ranking step (scoring candidates with a more expensive, more accurate relevance model after the cheap vector search narrows the field) addresses exactly this gap — and DocuQuery doesn't have one.
- **No handling of multi-part or multi-document questions whose pieces aren't all semantically close to the raw query.** A question like "compare the token-expiration policy to the password-rotation policy" needs chunks about two different topics, each of which is similar to a *different part* of the question — a single top-k vector search against the whole question as one block of text can easily miss one side of that. This simple architecture does one retrieval pass with the literal question text and nothing more.
- **No evaluation or measurement of retrieval or answer quality.** There is currently no way to systematically check whether the retriever is pulling the *right* chunks, or whether the final answer is actually faithful to the retrieved context, across more than one manually-inspected example. For a toy demo with one short document, eyeballing `response.txt` is sufficient; for a real multi-document system, it isn't.

Each of these four gaps is exactly what chapter 13, "Advanced RAG Techniques & Evaluation," exists to close — this chapter deliberately stops at the basic, working, end-to-end system so that chapter 13's improvements have a concrete baseline to improve upon.

## 10. Multi-document support

DocuQuery's full name is "Multi-Document RAG Knowledge Engine," even though the `__main__` demo only indexes one file. The architecture already supports many documents without any structural change — here's precisely why.

`create_vector_store(chunks)` takes whatever list of chunks you hand it and embeds/stores all of them into the same Chroma collection. Nothing about `Chroma.from_documents` requires those chunks to have come from one document — call `load_and_split()` once per file, concatenate the resulting chunk lists together, and pass the combined list into `create_vector_store()` once. Every chunk, regardless of which original file it came from, ends up embedded into the exact same vector space, searchable by the exact same retriever.

What keeps this from turning into an undifferentiated soup of text is the `source` metadata field that `PyPDFLoader` and `TextLoader` both attach automatically to every `Document` they produce (the same field `format_docs_with_sources` already reads in section 5). When a question comes in, `vector_db.as_retriever()` doesn't search "within document A" or "within document B" — it searches across the *entire* collection of chunks from *every* indexed document simultaneously, and returns whichever `k` chunks are most similar to the question, regardless of origin. If the top-2 most relevant chunks happen to be one from the security policy PDF and one from an onboarding guide text file, that's exactly what comes back — the system naturally retrieves across documents because similarity search doesn't know or care about document boundaries; the `source` metadata is purely there afterward, to let you (and the prompt's citation instruction) say *which* document a given fact actually came from.

This is the entire conceptual extension from "single-document RAG" to "multi-document knowledge engine": index everything into one shared vector store, keep `source` (and, for PDFs, `page`) metadata attached to every chunk, and let retrieval-by-similarity do the cross-document work automatically. No per-document routing logic, no separate indexes to query and merge — the vector store's similarity search already generalizes to any number of documents, for free.

## Quick recap

- **RAG** = retrieve relevant text from your own documents at query time and inject it into the prompt, so the model answers from real, current, specific information instead of relying solely on frozen pretrained knowledge — open-book exam vs. closed-book exam.
- **Two phases**: Indexing (offline, once per document: load → chunk → embed → store) and Query (online, once per question: embed question → retrieve → build prompt → generate). DocuQuery's `load_and_split`/`create_vector_store` are Phase A; `build_rag_chain(...).invoke(query)` is Phase B.
- **Loader selection by extension** (`PyPDFLoader` vs. `TextLoader`) lets one pipeline handle multiple file types by normalizing them into the same `Document` object shape.
- **`all-MiniLM-L6-v2` + Chroma** is a practical, mostly-free local stack: a small CPU-only embedding model and a free persistent local vector database, with `hnsw:space: cosine` as the correct similarity metric for text embeddings.
- **Retriever `k`** controls how many chunks come back per query — too low risks missing the fact that answers the question; too high dilutes the prompt with irrelevant content and wastes tokens. Same trade-off as chunk size, one level up the pipeline.
- **`format_docs_with_sources`** joins retrieved chunks with a clear `----` separator so the model can tell where one retrieved passage ends and the next begins, instead of reading them as one run-on blob.
- **The grounding system prompt** has three load-bearing instructions: answer ONLY from context (prevents fallback on stale/irrelevant memorized knowledge), explicitly say "Information not found in the context" when the context doesn't cover it (the single most important anti-hallucination instruction — it gives the model permission to admit it doesn't know instead of guessing), and always cite source/page (traceability — essential wherever "the AI said so" isn't an acceptable answer on its own, such as compliance).
- **The LCEL chain** `{"context": retriever | format_docs_with_sources, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()` runs retrieval-and-formatting and pass-through-the-question in parallel off the same input, merges their outputs into the prompt's two placeholders, sends the filled prompt to the LLM, and unwraps the response to a plain string.
- **End-to-end run**: DocuQuery's actual question about cross-VPC token expiration returns a specific, correctly-cited answer ("15 minutes... Section 4.2") that a raw LLM with no retrieval could only have hallucinated or declined to answer — the clearest possible demonstration of why retrieval matters.
- **Known limitations** (fixed `k`, no re-ranking, no multi-part/multi-document query handling, no evaluation) are honest gaps in this basic architecture, and exactly what chapter 13's advanced RAG techniques address.
- **Multi-document support** needs no new architecture — index every document's chunks into the same vector store, keep `source`/`page` metadata on each chunk, and similarity search naturally retrieves the most relevant chunks regardless of which document they came from.
