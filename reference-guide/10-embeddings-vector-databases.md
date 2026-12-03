# Embeddings & Vector Databases

## Where this fits in your GenAI journey

You've already called three different embedding APIs in your notebooks and stored vectors in both FAISS and ChromaDB — this chapter is where that scattered hands-on experience becomes a real mental model. Everything here is the foundation layer that the full RAG (retrieval-augmented generation) pipeline in chapter 12 is built on top of: get embeddings and vector search solid now, and chapter 12 becomes "plug the pieces together" rather than "learn new concepts while also building a pipeline."

## 1. What an embedding actually is, in plain English

An **embedding** is a piece of text (a word, a sentence, a paragraph, a whole document) converted into a list of numbers — a **vector**. That's the mechanical description. The part that makes it useful is this: the conversion is done so that texts with **similar meaning** end up with **similar vectors** — numerically close together in that list-of-numbers space — while texts with unrelated meaning end up numerically far apart.

Concretely, when your own code ran this in `4.1-embedding.ipynb`:

```python
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

text = "This is a tutorial on OPENAI embedding"
query_result = embeddings.embed_query(text)
len(query_result)
# 3072
```

the string `"This is a tutorial on OPENAI embedding"` stopped being a string at all — it became a list of 3,072 floating-point numbers. Two sentences that mean almost the same thing (say, "cancel my plan" and "terminate my subscription") will produce two 3,072-number lists that sit close to each other in that 3,072-dimensional space. Two sentences about unrelated topics ("cancel my plan" and "what's the weather tomorrow") will produce two lists that sit far apart. That geometric closeness-equals-meaning-closeness property is the entire reason embeddings are useful, and everything else in this chapter — similarity metrics, vector databases, retrieval — exists purely to exploit that one property efficiently.

**Where this came from.** Chapter 1 covered Word2Vec, which already demonstrated this idea at the word level: `king - man + woman ≈ queen` only makes sense because Word2Vec placed semantically related words near each other in vector space, and vector *arithmetic* on those positions tracked relationships like gender and royalty. Modern sentence/document embedding models are Word2Vec's direct descendants — same core idea (meaning → geometry), scaled up from single words to entire sentences and paragraphs.

**How it's actually computed now.** Word2Vec learned its vectors from word co-occurrence statistics with no attention mechanism at all. Modern embedding models — OpenAI's `text-embedding-3-large`, Ollama's `nomic-embed-text`, Hugging Face's `sentence-transformers` models — are built on the Transformer architecture from chapter 2, specifically the **encoder** half (the bidirectional, BERT-style variant chapter 2 described, which looks at an entire input at once rather than generating token-by-token). The difference from a chat model is in what comes out the other end: a decoder-only chat model outputs a probability distribution over the next token, repeated; an embedding model runs the input through the Transformer encoder and then **pools** the resulting per-token vectors (commonly by averaging them, or by taking a special summary token's vector) into a single fixed-length vector that represents the *entire* input's meaning. Same self-attention machinery from chapter 2 under the hood; different "head" bolted on top for a different job.

## 2. Why embeddings solve the keyword-search problem

Chapter 1 covered Bag-of-Words and TF-IDF — techniques that represent text by which exact words it contains. They work by counting and weighting literal word matches. That approach has a fundamental blind spot: if the query and the document don't share words, keyword search finds nothing, no matter how closely related the two actually are in meaning.

Here's the concrete failure case: a user searches **"how do I cancel my subscription"**, and the one document in your knowledge base that answers this question says **"terminating your membership"**.

Count the shared words between those two phrases: none. "cancel" vs. "terminating." "subscription" vs. "membership." Zero literal overlap. A TF-IDF or Bag-of-Words search engine would score that document no better than a completely unrelated one, because its entire scoring mechanism is built on counting matching tokens — and there's nothing to count.

An embedding model has no such blind spot, because it was trained on how language is actually used, not on literal string matching. It has seen, across its training data, that "cancel" and "terminate" show up in similar contexts, and that "subscription" and "membership" show up in similar contexts. So `embed_query("how do I cancel my subscription")` and `embed_query("terminating your membership")` land close together in vector space even though not a single word matches. This single property — meaning-based matching instead of word-based matching — is *why* embeddings are the backbone of every modern RAG system, and it's exactly the gap chapter 1's techniques couldn't close.

## 3. Embedding models in practice — the three you've already used

You've run three different embedding providers across your notebooks. They solve the identical problem (text → vector) with very different trade-offs.

### OpenAI's `text-embedding-3-large` (closed, API-based)

From `4.1-embedding.ipynb`:

```python
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

query_result = embeddings.embed_query("This is a tutorial on OPENAI embedding")
len(query_result)   # 3072
```

This calls OpenAI's hosted API over the network — every call costs a small amount of money, your text leaves your machine, and you get back a 3,072-number vector that is widely considered one of the highest-quality general-purpose embeddings available. Closed model: you can't inspect or run its weights yourself, only call the API.

Your notebook then does something worth understanding deeply:

```python
embeddings_1024 = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=1024)

query_result = embeddings_1024.embed_query("This is a tutorial on OPENAI embedding")
len(query_result)   # 1024
```

`text-embedding-3-large`'s *native* output is 3,072 numbers, but OpenAI trained this particular model family so that you can ask it to truncate/compress its output down to a smaller size — here, 1,024 — while keeping most of the semantic quality. **Why would you deliberately throw away information like this?** Every vector you store has to live somewhere and get compared against every query. A 1,024-number vector takes roughly a third of the storage of a 3,072-number vector, and similarity computations over it are correspondingly faster — at millions of stored vectors, that difference is the gap between a responsive application and a slow one. The trade-off is a small amount of retrieval quality lost in exchange for a real win in storage and speed. `dimensions=1024` is you explicitly choosing a point on that quality-vs-cost curve rather than accepting OpenAI's default.

### Ollama's local embedding models (free, private, on-device)

From `4.2-ollamaemnedding.ipynb`:

```python
from langchain_ollama import OllamaEmbeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

r1 = embeddings.embed_documents([
    "Alpha is the first letter of Greek alphabet",
    "Beta is the second letter of Greek alphabet",
])
len(r1[0])   # 768
```

Ollama runs the embedding model *on your own machine* — no API key, no per-call cost, no text ever leaving your laptop. The trade-off is the inverse of OpenAI's: you're bounded by your own hardware (CPU/GPU, RAM) rather than a provider's data center, and open local models generally trail the very best closed APIs on raw embedding quality, though the gap is often small enough not to matter for many use cases. `nomic-embed-text` here produces 768-number vectors — notice this is a *fixed* native dimensionality; unlike OpenAI's `dimensions` parameter, you don't get to ask Ollama's embedding models to resize their output on the fly.

### Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` (small, fast, free, open-weight)

From `4.3-huggingface.ipynb`:

```python
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

query_result = embeddings.embed_query("this is atest documents")
len(query_result)   # 384
```

`all-MiniLM-L6-v2` is deliberately small — it outputs only 384 numbers per text, versus 3,072 for OpenAI's full-size model and 768 for `nomic-embed-text`. It's also one of the most-downloaded `sentence-transformers` models on the Hugging Face Hub precisely because it hits a sweet spot: small enough to run fast on a CPU with no GPU required, free and open-weight (you can download and inspect the actual weights, unlike OpenAI's API-only model), and "good enough" in retrieval quality for a large share of real RAG use cases — the quality gap versus a much larger model matters far less than most people assume once you're retrieving the top few chunks from a modest-sized document collection.

This is exactly why your own `E:\GenAI\0- PROJECTS\DocuQuery\DocuQuery.py` project picked it:

```python
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
```

DocuQuery is an "enterprise knowledge assistant" over internal documents — it doesn't need (and can't justify the cost of) OpenAI's largest embedding model for every chunk of every document indexed. `all-MiniLM-L6-v2` gives DocuQuery free, fast, local embeddings with retrieval quality that's perfectly adequate for finding the right policy paragraph — a textbook example of matching the model to the actual requirement instead of reaching for the biggest option by default.

**The three side by side:**

| Model | Where it runs | Native vector size | Cost | Quality |
|---|---|---|---|---|
| `text-embedding-3-large` (OpenAI) | Hosted API | 3072 (resizable, e.g. to 1024) | Per API call | Very high |
| `nomic-embed-text` (Ollama) | Your machine | 768 | Free | Good |
| `all-MiniLM-L6-v2` (Hugging Face) | Your machine (or HF API) | 384 | Free | Good enough for most RAG |

## 4. Similarity metrics — the actual math intuition

Once two pieces of text are vectors, "are they similar?" becomes "how close are these two lists of numbers?" There are three standard ways to answer that, and they are **not interchangeable** — each measures a genuinely different geometric property.

**Cosine similarity** measures the **angle** between two vectors, completely ignoring how long (large-magnitude) either vector is. Picture two arrows drawn from the same origin point: cosine similarity asks "do these two arrows point in roughly the same direction?" — not "are these two arrows the same length?" Two vectors that point in exactly the same direction score 1 (maximally similar); vectors pointing in opposite directions score -1; perpendicular vectors score 0. For text embeddings, this is almost always the right question to ask, because a longer document and a short summary of it can produce a vector with different *magnitude* (overall "loudness") purely due to length, while still pointing in essentially the same *semantic direction* — and cosine similarity correctly treats those as similar. This is precisely why your `E:\GenAI\0- PROJECTS\DocuQuery\DocuQuery.py` explicitly configures it:

```python
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=db_dir,
    collection_metadata={"hnsw:space": "cosine"}
)
```

That `"hnsw:space": "cosine"` line is DocuQuery deliberately overriding Chroma's default distance function to cosine — telling Chroma explicitly "when you compare vectors, measure the angle between them, not raw distance." Higher cosine similarity = more similar. 1.0 is a perfect match.

**Dot product** is closely related mathematically to cosine similarity, but it is affected by both the angle *and* the magnitude of each vector — a vector that's simply "bigger" (larger numbers throughout) will produce a larger dot product with everything, even without being more semantically relevant. Some embedding models are specifically trained so their vectors are always unit length (magnitude exactly 1), in which case dot product and cosine similarity become mathematically identical — but if that normalization hasn't been done, dot product can be a misleading similarity signal because it's partly measuring vector size rather than vector direction.

**Euclidean distance (L2 distance)** is the most intuitive of the three: it's literally the straight-line distance between two points, the same formula as finding the distance between two dots on a graph (extended to however many dimensions the vector has — generalized Pythagorean theorem). This is exactly what your own FAISS notebook returns:

```python
docs_and_score = db.similarity_search_with_score(query)
```

The markdown cell right above that call in `5.1-Faiss.ipynb` states it directly: *"The returned distance score is L2 distance. Therefore, a lower score is better."*

**The gotcha worth internalizing, because it genuinely trips people up:** with cosine similarity (and most things people casually call a "similarity score"), **higher is better** — 1.0 means identical, 0 means unrelated. But L2 is a *distance*, not a similarity, and with distance, **lower is better** — a score of 0 means the two vectors are literally identical (zero distance apart), and larger numbers mean further apart, less related. If you mentally default to "bigger score = more relevant" (a reasonable habit from cosine similarity) and then look at FAISS's `similarity_search_with_score` output without remembering it's L2, you will read the results backwards — treating the *worst* match as the best one. Always check which metric a given method actually returns before interpreting the number.

## 5. Vector databases: the problem beyond "a list of vectors"

Once you understand that similarity search is just "compute closeness between the query vector and every stored vector, then return the closest ones," an obvious naive approach suggests itself: store every vector in a plain list or array, and on every query, loop through the entire list computing the distance to each one, then sort.

This works completely fine for 100 documents — the computation is trivial and finishes in milliseconds. It becomes **catastrophically slow** at 10 million vectors, because that approach (called a "flat" or "brute-force" search) is fundamentally $O(n)$: double the number of stored vectors, double the time every single query takes, with no way around it short of buying more compute. A production RAG system backing a chatbot can't make every user wait seconds for a brute-force scan of a multi-million-document index on every message.

Vector databases solve this with **specialized indexing structures** — data layouts specifically designed to answer "what's near this point?" *without* checking every single stored point. The one you've already configured by name is **HNSW** (Hierarchical Navigable Small World graphs) — this is exactly what Chroma's `collection_metadata={"hnsw:space": "cosine"}` setting is named after; `hnsw:space` is telling Chroma's HNSW index which distance function to use internally. Plainly put: HNSW is a shortcut data structure — think of it as a multi-layered map that lets a search "jump" toward the right neighborhood quickly and then only carefully check the handful of candidates nearby, rather than visiting every single stored vector one at a time. It finds results that are *approximately* the closest (not always mathematically guaranteed to be the single, exact, provably-closest match) in exchange for being dramatically faster at scale — a trade almost every real-world use case is happy to take, since "pretty much the most relevant chunk" and "the literal, provably most relevant chunk" are indistinguishable in practice to whoever reads the final answer.

This indexing is the actual reason "vector database" is a meaningful category of software, distinct from "a file with some numbers in it": it's the specialized machinery that makes similarity search remain fast as your data grows from hundreds to hundreds of millions of vectors.

## 6. FAISS in depth

**What it actually is:** FAISS (Facebook AI Similarity Search) — your own `5.1-Faiss.ipynb` notebook quotes this directly — is "a library for efficient similarity search and clustering of dense vectors," built by Meta AI research. The critical word is **library**, not database or server. FAISS runs **in-process**, inside your own Python program's memory — there's no separate server to start, no network calls, no client/server protocol. That's exactly why it's extremely fast: there's no network round-trip at all, just function calls operating on data sitting in RAM.

**Building and querying it**, grounded in your notebook:

```python
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
db = FAISS.from_documents(docs, embeddings)

query = "How does the speaker describe the desired outcome of the war?"

# returns just the matching Document objects, ranked by closeness
docs = db.similarity_search(query)

# returns (Document, score) tuples — score is L2 distance, lower = better (section 4)
docs_and_score = db.similarity_search_with_score(query)
```

**`.as_retriever()`** converts the FAISS index into a LangChain `Retriever` object — the standard interface LangChain chains expect for "a thing that takes a query string and returns relevant documents." This is what makes a vector store swappable inside a chain without touching the chain's logic:

```python
retriever = db.as_retriever()
docs = retriever.invoke(query)
```

Your `1.1.2-Simpleapp.ipynb` notebook shows exactly this retriever plugged straight into `create_retrieval_chain`, downstream of nothing more than a different `vectorstore=` value than the Chroma examples elsewhere — same chain code, different backing store.

**FAISS's main limitation:** it's a library, not a full database, so out of the box it has no built-in persistence, no server process, and no metadata filtering the way a real vector database offers (recall section 9 below). That said, LangChain's FAISS wrapper *does* support saving an index to disk and reloading it, which your notebook demonstrates:

```python
db.save_local("faiss_index")

new_db = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)
```

Note that `allow_dangerous_deserialization=True` is required because loading a FAISS index on disk involves Python's `pickle` deserialization — fine for an index you created yourself, but a real security consideration if you were ever loading an index file from an untrusted source.

## 7. ChromaDB in depth

**What makes Chroma different from FAISS:** Chroma describes itself (per your own notebook's markdown cell) as "an AI-native open-source vector database focused on developer productivity and happiness." The operative word is **database**, not library. Chroma isn't just a fast similarity-search routine — it's a system with built-in **persistence** (saving and reloading data without you manually serializing anything), **metadata filtering** (section 9), and **collection management** (named, organized groups of vectors), all handled for you as part of the product rather than something you bolt on yourself.

**Persistence**, grounded in your `5.2-Chroma.ipynb`:

```python
# Save to disk
vectordb = Chroma.from_documents(
    documents=splits, embedding=embedding, persist_directory="./chroma1_db"
)

# Reload from disk later — a fresh Chroma object, same stored vectors
db2 = Chroma(persist_directory="./chroma1_db", embedding_function=embedding)
docs = db2.similarity_search(query)
```

`persist_directory` is the entire pattern: point Chroma at a folder once when you create the collection, and anytime afterward you can reconstruct the exact same vector store from that folder without re-embedding a single document — a meaningful cost and time saving once you're embedding anything beyond toy-sized text, since re-embedding means paying for (or re-running) every embedding call again.

**Configuring the similarity metric** via `collection_metadata`, exactly as DocuQuery does and as covered in section 4 above:

```python
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=db_dir,
    collection_metadata={"hnsw:space": "cosine"}
)
```

Chroma's default distance metric (when you don't pass `collection_metadata` at all, as in your plain `5.2-Chroma.ipynb` examples) is not necessarily cosine — DocuQuery's explicit override exists because cosine is the metric that best matches how `sentence-transformers` models like `all-MiniLM-L6-v2` were trained to be compared (section 4), and leaving it at a mismatched default can quietly degrade retrieval quality without throwing any error at all.

## 8. Beyond FAISS and Chroma: the broader landscape

FAISS and Chroma cover a lot of real use cases, but they're not the only options, and a senior engineer should at least recognize these names and roughly where they fit:

- **Pinecone** — a fully managed, cloud-hosted vector database. You never run a server; you call an API, and Pinecone handles scaling, indexing, and availability behind the scenes. Built specifically for production workloads at large scale. Costs money (usage-based pricing), and you give up low-level infrastructure control in exchange for not having to operate anything yourself.
- **Weaviate** — open-source, and flexible about deployment: self-host it yourself, or use Weaviate's managed cloud offering. Notable for built-in **hybrid search** — combining vector similarity search with traditional keyword search in a single query, useful when pure semantic matching alone (section 2) occasionally misses an exact term a user actually typed, like a product SKU or an exact legal clause number.
- **Qdrant** — open-source and written in Rust, which is largely why it's known for strong raw performance, plus particularly capable metadata filtering (section 9) at scale.

**Honest comparison table:**

| | FAISS | Chroma | Pinecone | Weaviate / Qdrant |
|---|---|---|---|---|
| What it is | In-process library | Embedded/client-server database | Fully managed cloud service | Self-hostable production database |
| Persistence | Manual (`save_local`/`load_local`) | Built-in (`persist_directory`) | Built-in (managed) | Built-in |
| Metadata filtering | Not built-in | Yes | Yes | Yes (Qdrant especially strong) |
| Cost | Free | Free | Pay for usage | Free (self-hosted) or paid (managed cloud) |
| Operational overhead | None (just a library) | Low — great for local dev | None — fully managed | Higher — you run and maintain the service |
| Best for | Pure, fastest in-process similarity search, no server needed | Prototyping and small-to-medium production | Production at large scale, no infra team | Production with full infra control |

## 9. Metadata filtering — why pure similarity search isn't enough

Pure similarity search answers one question: "which stored vectors are closest to this query vector?" Real systems almost always need to answer a more specific question: **"which stored vectors are closest to this query vector, but *only* among the ones that satisfy some additional condition?"**

The canonical example: "find the most similar chunks, but only from documents tagged `department: engineering`." Vector similarity alone has no concept of "department" at all — it only knows geometric closeness. **Metadata filtering** is what Chroma, Pinecone, Weaviate, and Qdrant add on top: every stored vector carries an attached metadata dictionary (arbitrary key-value structured data, like `{"department": "engineering", "doc_id": 42, "date": "2024-03-01"}`), and a query becomes a hybrid of *two* operations — first narrow the candidate set down to only vectors whose metadata satisfies the filter condition, then rank what's left by vector similarity. This is precisely the kind of thing FAISS does not give you out of the box (section 6), and it's a real, practical reason to pick a fuller vector database over a bare FAISS index once your use case needs it.

This matters directly for the kind of enterprise/compliance context your own `DocuQuery` project is framed around. In any multi-tenant or access-controlled RAG system, retrieval can't just be "find the most semantically relevant chunk in the entire index" — it has to be "find the most semantically relevant chunk *among only the documents this specific user or tenant is authorized to see*." Without a metadata filter enforcing that boundary at query time, a pure similarity search has no mechanism to stop it from surfacing — and then having the LLM summarize — content from a document the requesting user was never supposed to access. Tagging every chunk with something like `{"tenant_id": ..., "allowed_roles": [...]}` at ingestion time, and filtering on it at query time, is how access control gets enforced in a RAG pipeline, rather than being bolted on as an afterthought once a document is already generated into an answer.

## 10. Practical guidance: choosing an embedding model and vector store

A decision framework, rather than one "best" answer, because the right choice genuinely depends on the constraint that matters most for a given project:

- **Prototyping or learning** → a small Hugging Face embedding model (`all-MiniLM-L6-v2`) + Chroma. Free, fast to iterate on, no API keys to manage, nothing to deploy — exactly the combination your own `DocuQuery` project already settled on.
- **Need the absolute best retrieval quality and cost isn't the deciding factor** → OpenAI's (or Azure OpenAI's) embedding models, e.g. `text-embedding-3-large`. You pay per call, but you get the strongest general-purpose semantic quality available via a simple API.
- **Fully private / offline requirement** (no data leaving your network, a hard constraint in many regulated or enterprise environments) → Ollama embeddings (e.g. `nomic-embed-text`) paired with Chroma or FAISS running locally. Nothing ever reaches a third-party API.
- **Production scale, millions of vectors, and no desire to run infrastructure yourself** → Pinecone. You trade a recurring cost for not needing to operate, scale, or maintain a database.
- **Production scale with a requirement for full control over your own infrastructure** (data residency requirements, custom networking, no reliance on a third-party's uptime) → Weaviate or Qdrant, self-hosted.

## Quick recap

- **Embeddings** turn text into vectors positioned so that similar meaning = close vectors — the property every other concept in this chapter exploits.
- **Word2Vec (chapter 1)** is the direct conceptual ancestor of modern embedding models; the **Transformer encoder (chapter 2)**, pooled into a single output vector, is the actual mechanism modern embedding models use.
- **Embeddings beat keyword search** on meaning-based matches with zero word overlap (e.g. "cancel my subscription" vs. "terminating your membership") — exactly the case chapter 1's TF-IDF/BoW cannot handle.
- **`text-embedding-3-large` (OpenAI)** — hosted, highest quality, costs per call; its `dimensions` parameter lets you shrink the output vector (e.g. to 1024) to trade a little quality for real storage/speed savings.
- **`nomic-embed-text` (Ollama)** — free, private, runs locally, fixed native dimensionality (768), no resize option.
- **`all-MiniLM-L6-v2` (Hugging Face)** — small (384-dim), fast, free, open-weight; chosen by `DocuQuery` because it's good enough for most RAG retrieval at a fraction of the size/cost of larger models.
- **Cosine similarity** measures the angle between vectors (magnitude-independent) — the standard choice for text embeddings, and what `DocuQuery`'s `collection_metadata={"hnsw:space": "cosine"}` explicitly selects. Higher is better.
- **Dot product** is like cosine similarity but also affected by vector magnitude — only equivalent to cosine when vectors are normalized to unit length.
- **Euclidean / L2 distance** is straight-line distance between two points — what FAISS's `similarity_search_with_score` returns. **Lower is better** — the opposite direction from cosine similarity, and a real, documented gotcha worth double-checking every time.
- **Vector databases exist because brute-force search doesn't scale** — looping through every stored vector is fine at 100 documents, catastrophic at 10 million.
- **HNSW** (Hierarchical Navigable Small World graphs) — what Chroma's `hnsw:space` setting names — is a shortcut indexing structure that finds approximately the closest vectors fast, without checking every single one.
- **FAISS** is an in-process library (not a server/database) built by Meta — extremely fast, no built-in persistence or metadata filtering, but LangChain's wrapper supports `save_local`/`load_local` to disk; `.as_retriever()` plugs it into a LangChain chain.
- **Chroma** is a full vector database — built-in persistence via `persist_directory`, metadata filtering, collection management — not just a similarity-search library.
- **Pinecone** (fully managed cloud, costs money, no infra to run), **Weaviate** (self-host or managed, built-in hybrid search), and **Qdrant** (self-hosted, Rust, strong performance/filtering) round out the landscape beyond FAISS/Chroma.
- **Metadata filtering** turns pure vector search into "closest vectors among only those matching a structured condition" — essential for enterprise/compliance use cases like restricting retrieval to documents a given user or tenant is authorized to see.
- **Decision framework:** prototyping → Chroma + small HF model; best quality regardless of cost → OpenAI/Azure embeddings; fully private → Ollama + Chroma/FAISS; scale without running infra → Pinecone; scale with full infra control → Weaviate/Qdrant self-hosted.
