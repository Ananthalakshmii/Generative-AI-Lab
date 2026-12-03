# Advanced RAG Techniques & Evaluation

## Where this fits in your GenAI journey

Chapter 12 built DocuQuery: a complete, working RAG pipeline — load, chunk, embed, store, retrieve top-`k`, generate — and it ended by naming its own honest limitations: a fixed `k` regardless of how hard the question is, no re-ranking of what comes back from the vector search, no handling of questions whose pieces don't all look similar to the raw query text, and no systematic way to measure whether any of it is actually working. This chapter is new ground for your `E:\GenAI` repo — nothing here has been built yet — and it exists specifically to close those four gaps, one technique at a time, so you leave with both the vocabulary and the working code patterns that separate a tutorial RAG demo from a production one.

## 1. Why "more advanced" RAG is needed at all

Each of DocuQuery's four named limitations has a concrete failure mode. Worth seeing each one actually break something, rather than taking it on faith:

**Fixed `k` regardless of query complexity.** DocuQuery hardcodes `search_kwargs={"k":2}`. Ask it "what is the maximum token expiration permitted for cross-VPC microservices?" and 2 chunks is plenty — the answer lives in one sentence. Now ask it "compare the token-expiration policy to the password-rotation policy and tell me which one changed more recently." That answer needs chunks about *two different policies*, possibly a third chunk with revision dates, and `k=2` may hand back two chunks about the same policy because they happen to be the two closest vectors to the combined question — leaving the other policy entirely unrepresented in the context. There's no single right value of `k` because the right value depends on the question, and a fixed value is a guess that's right for some queries and silently wrong for others.

**No re-ranking.** Vector similarity measures *meaning overlap between the question and a chunk*, not *how well the chunk actually answers the question* — the two usually correlate but aren't the same thing. Suppose the security policy document also contains a chunk: "Section 7.1: Legacy systems predating 2019 are exempt from the mTLS requirement but must still comply with token expiration limits." That chunk mentions "token expiration" and is lexically close to the query, so it might out-rank the real answer (Section 4.2's "15 minutes") in raw cosine similarity, even though it's about an edge case, not the general rule. Vector search alone has no second pass that asks "but which of these *actually* answers the question best" — it just returns whatever was geometrically closest.

**No handling of multi-part / multi-document queries whose pieces aren't individually close to the raw query.** This is the sharpest failure. Imagine the document has two non-adjacent chunks: Chunk A says "mTLS certificates are rotated automatically every 90 days by the internal Key Vault," and Chunk B, pages later, says "Any credential rotated under the automatic Key Vault policy inherits the 15-minute token lifetime cap defined in Section 4.2." Someone asks: "If a certificate just got auto-rotated, how long is the resulting token valid for?" Neither chunk alone looks like a strong match for that sentence as a whole — Chunk A is about certificate rotation (no mention of token *validity*), Chunk B is about inheritance rules (no mention of *rotation*). A single embedding of the full question, compared against single embeddings of each chunk, can easily rank both below some chunk that superficially mentions both words "rotation" and "token" without actually connecting them. The question needs synthesis across two chunks that don't individually look like the answer.

**No evaluation.** When you change chunk size from 1000 to 500, swap `all-MiniLM-L6-v2` for a bigger embedding model, or add any technique from this chapter — did the system get *better*? DocuQuery today has no answer to that beyond "I tried a question and the printed response looked reasonable." That's fine for a one-document demo you're reading by eye; it falls apart the moment you have real users, a growing document set, and a backlog of tuning ideas competing for your time.

These four gaps are not the same problem wearing different hats — they split naturally into **retrieval problems** (sections 2–6: get the *right* chunks), **retrieval-quality-control problems** (section 7: notice when retrieval failed and do something about it), and a **measurement problem** (sections 9–12: know whether any of the above actually helped). The toolbox below is organized in that order.

## 2. Hybrid search (vector + keyword)

**The problem.** Chapter 10 sold vector/semantic search as superior to classic keyword search because it matches on *meaning*, not exact words — a query about "cash flow problems" can retrieve a chunk that says "the company is struggling to meet short-term obligations" even though not one word overlaps. That's a real advantage. But it has a mirror-image weakness: embeddings compress text into a few hundred numbers representing *roughly what it's about*, which means they're bad at preserving **exact tokens** — product codes, error codes, part numbers, specific names, acronyms. Ask DocuQuery's security-policy index "what does error code `ERR-4092` mean?" and a purely semantic retriever might return chunks about error handling *in general* that are nowhere near as useful as a chunk that happens to contain the literal string `ERR-4092`, because to the embedding model, `ERR-4092` doesn't mean much more than "some error code" — it has no real semantic content to anchor on. For exact-identifier queries, plain keyword matching can outperform semantic search outright.

**BM25, briefly.** The classic answer to "does this document contain these exact words, weighted by how distinctive and how frequent they are" is **BM25** (Best Match 25) — a refined, probabilistically-motivated descendant of the TF-IDF (term frequency–inverse document frequency) scoring you'd have met back in chapter 1's NLP foundations. It scores a document highly if it contains the query's exact terms, gives more weight to rare/distinctive terms than common ones, and (its key TF-IDF improvement) dampens the benefit of a term appearing many times in one document so repetition can't be gamed. It knows nothing about meaning — `"token"` and `"credential"` are unrelated strings to BM25 — but it is extremely good at exactly what embeddings are weak at: exact-token matching.

**The technique: combine both, then merge.** Run the same query through a vector retriever and a BM25 keyword retriever in parallel, then merge the two ranked lists into one — usually by normalizing each list's scores and summing them, weighted (a common starting point is roughly equal weight, tuned from there). LangChain packages this merge step as `EnsembleRetriever`.

```python
# Illustrative — hybrid retrieval, not yet in the repo.
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# `chunks` here is the same list of Document objects DocuQuery's
# load_and_split() already produces.
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

vector_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6],  # tuned toward semantic, keeping keyword as a safety net
)

results = hybrid_retriever.invoke("what does error code ERR-4092 mean?")
```

**The trade-off.** You now maintain two indexes (a BM25 index over raw text alongside the vector store) instead of one, pay the latency of two retrieval calls instead of one, and introduce a weighting hyperparameter that needs tuning on your own query mix. Reach for hybrid search when your documents genuinely contain exact identifiers users will query by — policy numbers, SKUs, error codes, person names; for prose-heavy, narrative content where users ask conceptual questions, plain vector search is usually enough and the extra machinery isn't worth it.

## 3. Re-ranking

**The problem it solves.** Vector similarity is cheap to compute at scale — that's precisely why it works for search in the first place. A vector database can compare one query embedding against millions of pre-computed chunk embeddings in milliseconds, because all the expensive work (embedding every chunk) happened once, offline, at indexing time (chapter 12's Phase A). But "cheap and fast" and "maximally accurate" are in tension: the model only sees the query and each chunk *separately*, as two independent points in vector space, and never gets to look at them *together*. As section 1 showed, two chunks that need to be read jointly, or a near-miss chunk that superficially resembles the query, can easily end up mis-ranked relative to true relevance.

**The technique: two-stage retrieval.** Stage one — the fast retriever (vector search, optionally hybrid as in section 2) — pulls a deliberately *larger* candidate set than you'd ever send to the LLM: not top-3, but top-20 or top-30. Cast a wide net cheaply. Stage two hands those 20–30 candidates to a **cross-encoder**: a model that takes the query *and one candidate chunk together*, as a single joint input, and outputs a relevance score for that specific pair. Because the cross-encoder actually reads the query and the chunk side by side — rather than comparing two embeddings that were each computed in isolation, with no knowledge of each other at the time — it captures interactions a cosine-similarity comparison structurally cannot: it can notice that chunk X contains the exact entity the question asks about, or that chunk Y is topically close but answers a different sub-question than the one asked. Re-run that joint scoring across all 20–30 candidates, sort by the new score, and keep only the best 3–5 to actually put in the LLM's prompt.

**Why not just use the cross-encoder for everything?** Because a cross-encoder has to do a fresh forward pass for *every single query–document pair* — it cannot pre-compute anything about a document ahead of time the way an embedding model can, since its whole value is in looking at the query and document jointly. Run it against a million documents per query and you've turned a millisecond vector lookup into a search that takes far too long for a live user request. Run it against only the 20–30 survivors of a cheap first pass, and the cost is trivial. That's the entire reason the two-stage pattern exists: use the cheap, imprecise retriever to throw away the 99.998% of chunks that are obviously irrelevant, and spend the expensive, precise model's budget only on the close calls.

```python
# Illustrative — cross-encoder re-ranking, not yet in the repo.
from sentence_transformers import CrossEncoder

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, candidates: list, top_n: int = 4):
    # Stage 2: score every (query, candidate) pair jointly.
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, score in ranked[:top_n]]

# Stage 1: cheap, wide vector search.
candidates = vector_db.as_retriever(search_kwargs={"k": 20}).invoke(query)
# Stage 2: slow but accurate re-score, keep only the best few.
final_context = rerank(query, candidates, top_n=4)
```

**The trade-off.** Re-ranking adds a real latency cost (one extra model call per query, over 20–30 candidates) and, if you use a hosted re-ranking API instead of a local cross-encoder, a real dollar cost per query. In exchange, it's one of the highest-leverage single additions you can make to a mediocre RAG pipeline — it's common for teams to find that re-ranking fixes more wrong answers than any other single change, because so many retrieval failures are "the right chunk was in the candidate set, just ranked 7th" rather than "the right chunk wasn't retrieved at all."

## 4. Query transformation techniques

Hybrid search and re-ranking both improve *how candidates are scored*. Query transformation attacks a different problem: sometimes the issue isn't the scoring — it's the query itself. If the user's exact wording is a poor match for how the answer is phrased in the source document, no amount of better scoring over the same single query embedding will fix it, because you're searching with the wrong representation of what you're looking for. These three techniques all change *what you search with*, not how you score what comes back.

### 4a. Multi-query retrieval

**The problem.** A single question can be phrased many different ways, and a user asks it in exactly one of them. "What is the maximum token expiration permitted for cross-VPC microservices?" and "how long can an inter-service auth token stay valid?" are the same question, but their embeddings won't be identical, and a chunk phrased closer to the second wording than the first might rank lower than it should for a user who happened to ask the first way.

**The technique.** Ask the LLM itself to generate several alternative phrasings of the user's question, retrieve separately for each phrasing, then merge and deduplicate the results before re-ranking/sending to the generation step. More phrasings searched means more chances that at least one of them lands close to however the answer happens to be worded in the document.

```python
# Illustrative — multi-query retrieval, not yet in the repo.
from langchain.retrievers.multi_query import MultiQueryRetriever

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_db.as_retriever(search_kwargs={"k": 5}),
    llm=llm,  # DocuQuery's existing ChatGroq instance
)

# Internally: the LLM generates ~3 reworded variants of the question,
# retrieves top-5 for each, and returns the deduplicated union.
results = multi_query_retriever.invoke(
    "what is the maximum token expiration permitted for cross-vpc microservices?"
)
```

**The trade-off.** One extra LLM call per query (to generate the rephrasings) and multiple retrieval calls instead of one — more latency and cost for better recall on queries where wording mismatch was the actual problem.

### 4b. HyDE (Hypothetical Document Embeddings)

**The problem, precisely.** Vector search embeds the user's *question* and compares it against embeddings of document *chunks* — but a question and its answer are often structurally very different pieces of text. "What is the maximum token expiration for cross-VPC microservices?" is a question: short, interrogative, framed around what's unknown. "Token expiration must not exceed 15 minutes" is a declarative statement of fact, with none of the question's grammar. Even when they're about the exact same fact, a question's embedding and its answer's embedding aren't guaranteed to sit especially close together in vector space, because the embedding model is also picking up on the fact that one *reads like a question* and the other *reads like a statement*.

**The clever, counterintuitive fix.** Instead of embedding the user's question and searching with that, ask the LLM to first *write a hypothetical answer* to the question — a plausible-sounding, invented passage that *would* answer it, with no guarantee it's factually correct — and embed *that* instead. A hypothetical answer, even a wrong one, is structurally much more similar to a real answer chunk (declarative, factual-sounding prose) than the original question ever was, so searching with its embedding finds the real answer chunk more reliably. The hypothetical document itself is thrown away the moment its embedding has been used to search — it never gets shown to the user and never needs to be accurate, only *shaped like* a real answer.

```python
# Illustrative — HyDE, not yet in the repo.
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

hyde_prompt = ChatPromptTemplate.from_template(
    "Write a short, plausible passage that would answer this question. "
    "It does not need to be factually verified — it only needs to read "
    "like a real answer, in the style of a company policy document.\n\n"
    "Question: {question}"
)
hyde_chain = hyde_prompt | llm | StrOutputParser()

def hyde_retrieve(question: str, k: int = 4):
    hypothetical_answer = hyde_chain.invoke({"question": question})
    # Search using the hypothetical answer's embedding, not the question's.
    return vector_db.similarity_search(hypothetical_answer, k=k)

results = hyde_retrieve(
    "what is the maximum token expiration permitted for cross-vpc microservices?"
)
```

**The trade-off.** One extra LLM call per query to generate the hypothetical document, and the technique's quality depends on the LLM actually producing something stylistically close to the real document's register — a hypothetical answer written in the wrong style (too casual, wrong domain vocabulary) can embed no better, or worse, than the raw question. It tends to help most exactly in the case described above: domains where questions and answers are phrased very differently (legal, policy, academic text) rather than FAQ-style content where questions and answers already look alike.

### 4c. Query decomposition

**The problem.** Some questions aren't hard because of wording mismatch — they're hard because they're actually *several questions stapled together*. "Compare the token-expiration policy to the password-rotation policy and tell me which one changed more recently" requires facts from (at least) three different places in the document: what the token policy says, what the password policy says, and revision history for each. A single retrieval pass, searching with the whole compound question as one embedding, is asking one vector to represent three different information needs at once — it will inevitably be pulled toward whichever sub-topic dominates the question's wording, at the expense of the others.

**The technique.** Have the LLM break the compound question into simpler, independent sub-questions, retrieve separately for each sub-question (each a focused, single-topic query that embeds and searches far more precisely than the compound original), and then synthesize a final answer from all the sub-answers together.

```python
# Illustrative — query decomposition, not yet in the repo.
decompose_prompt = ChatPromptTemplate.from_template(
    "Break the following question into the smallest set of simple, "
    "independent sub-questions needed to answer it fully. "
    "Return one sub-question per line, nothing else.\n\nQuestion: {question}"
)
decompose_chain = decompose_prompt | llm | StrOutputParser()

def decomposed_rag(question: str):
    sub_questions = [q.strip() for q in decompose_chain.invoke({"question": question}).split("\n") if q.strip()]

    sub_answers = []
    for sub_q in sub_questions:
        docs = vector_db.as_retriever(search_kwargs={"k": 4}).invoke(sub_q)
        context = format_docs_with_sources(docs)  # DocuQuery's existing helper
        sub_answer = (prompt | llm | StrOutputParser()).invoke(
            {"context": context, "question": sub_q}
        )
        sub_answers.append(f"Q: {sub_q}\nA: {sub_answer}")

    synthesis_prompt = ChatPromptTemplate.from_template(
        "Using these sub-answers, give one combined answer to the original question.\n\n"
        "Original question: {question}\n\nSub-answers:\n{sub_answers}"
    )
    return (synthesis_prompt | llm | StrOutputParser()).invoke(
        {"question": question, "sub_answers": "\n\n".join(sub_answers)}
    )
```

**The trade-off.** This is the most expensive technique in this section — one LLM call to decompose, one retrieval + one generation call *per sub-question*, and one more LLM call to synthesize. It is also the one most directly aimed at DocuQuery's named "multi-part/multi-document query" gap, because it's the only technique here that structurally guarantees each sub-topic gets its own dedicated retrieval pass instead of competing for representation in one combined query vector.

## 5. Parent-document / small-to-big retrieval

**The problem.** Chapter 11 already surfaced this tension without fully resolving it: a *small* chunk embeds more precisely (less unrelated text diluting its vector, so it matches a focused query more sharply), but a small chunk also hands the LLM very little surrounding context to actually write a good answer from — it might contain the one sentence that matches the query while missing the paragraph *around* it that explains caveats, exceptions, or related detail the user also needed. Make chunks bigger to fix the context problem and you're back to diluted embeddings and worse retrieval precision. Chunk size alone can't win both sides of this trade-off at once.

**The technique.** Don't force one chunk size to do both jobs. Split documents at two granularities: small "child" chunks (indexed and searched over, for retrieval precision) and larger "parent" chunks or whole sections that each child belongs to (never searched directly, but linked by ID to their children). Search happens over the small chunks — sharp, precise matches. But when a small chunk is selected as a result, you don't hand *it* to the LLM; you look up and hand over its *parent* — the bigger surrounding passage — giving the generation step the richer context a small chunk alone couldn't provide.

```python
# Illustrative — parent-document retrieval, not yet in the repo.
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)  # big: for the LLM
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)    # small: for search

parent_doc_retriever = ParentDocumentRetriever(
    vectorstore=vector_db,            # only CHILD chunks get embedded/indexed here
    docstore=InMemoryStore(),         # holds full PARENT chunks, keyed by id
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
parent_doc_retriever.add_documents(docs)  # docs = loader output, pre-split

# Search matches against small chunks, but returns their large parents.
results = parent_doc_retriever.invoke(
    "what is the maximum token expiration permitted for cross-vpc microservices?"
)
```

**The trade-off.** You now store two versions of your content (parents in a docstore, children in the vector index) and the retrieval step does an extra lookup from child match to parent content — modest added complexity and storage, in exchange for getting precise matching *and* rich context instead of being forced to compromise on chunk size as a single number.

## 6. Contextual compression

**The problem.** Even a correctly-retrieved chunk is rarely *entirely* relevant — a 1000-character chunk that genuinely contains the answer to a narrow question also contains sentences before and after it that don't, and every one of those irrelevant sentences is tokens the LLM has to read (cost), and noise it has to see past to find the signal (risk of a slightly worse or less focused answer).

**The technique.** After retrieval, run one more cheap pass — often a smaller/faster LLM call, or even a lightweight extraction model — whose only job is to strip each retrieved chunk down to the portion that's actually relevant to *this specific query*, before any of it reaches the main generation prompt. This is compression in the sense of "fewer, more relevant tokens," not file compression.

```python
# Illustrative — contextual compression, not yet in the repo.
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(llm)  # reuses DocuQuery's ChatGroq instance

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vector_db.as_retriever(search_kwargs={"k": 5}),
)

# Each of the 5 retrieved chunks is trimmed down to just the
# sentences relevant to the query, before generation sees them.
compressed_context = compression_retriever.invoke(
    "what is the maximum token expiration permitted for cross-vpc microservices?"
)
```

**The trade-off.** One extra LLM (or extraction model) call per retrieved chunk, which adds latency and cost in direct proportion to `k` — compressing 5 chunks means 5 extra calls (or one batched call, depending on implementation). Worth it when chunks are large and only partially relevant, and when per-query token cost at scale genuinely matters; not worth it if your chunks are already small and tightly focused (section 5's small child chunks, for instance, may need little to no further compression).

## 7. Self-RAG and Corrective RAG (CRAG), conceptually

**The gap this closes, precisely.** DocuQuery's system prompt already has an anti-hallucination instruction: "if the answer cannot be deduced from the context, explicitly state 'Information not found in the context.'" That's a real safeguard, but it's a *generation-time* safeguard — it relies on the LLM noticing, after the fact, while it's writing the answer, that the context it was handed doesn't actually support an answer. It does nothing to prevent bad context from being retrieved in the first place, and it depends entirely on the model reliably catching its own gap every time, which it won't always do.

**Self-RAG and Corrective RAG (CRAG) move that check earlier**, to *retrieval time*, before generation ever starts. The core idea in both: after retrieving candidate chunks, explicitly ask the LLM (or a lightweight classifier) a critique question — "are these retrieved documents actually relevant and sufficient to answer this question?" — as its own separate step, before committing to generating a final answer from them.

- If the critique says **yes, these are good enough**, generation proceeds normally, same as the basic pipeline.
- If the critique says **no, these are weak or insufficient**, the system doesn't just shrug and generate from poor context anyway — it triggers a fallback: reformulate the query and retry retrieval (section 4), broaden the search (raise `k`, or switch to hybrid search), fall back to a different source entirely (a live web search, if the system has one), or, failing all of that, explicitly tell the user up front that a good answer couldn't be found — a decision made *before* generation wastes a model call on context that was never going to produce a trustworthy answer.

```python
# Illustrative — Corrective-RAG-style retrieval critique, not yet in the repo.
critique_prompt = ChatPromptTemplate.from_template(
    "Question: {question}\n\nRetrieved context:\n{context}\n\n"
    "Does this context contain enough relevant information to answer the "
    "question well? Answer with exactly one word: YES or NO."
)
critique_chain = critique_prompt | llm | StrOutputParser()

def corrective_rag(question: str):
    docs = vector_db.as_retriever(search_kwargs={"k": 5}).invoke(question)
    context = format_docs_with_sources(docs)

    verdict = critique_chain.invoke({"question": question, "context": context}).strip().upper()

    if verdict == "NO":
        # Fallback: broaden the search instead of generating from weak context.
        docs = hybrid_retriever.invoke(question)  # from section 2, wider net
        context = format_docs_with_sources(docs)
        # A real system might also re-check here, or fall back to web search,
        # or return "I don't have a good source for this" directly.

    return (prompt | llm | StrOutputParser()).invoke({"context": context, "question": question})
```

Self-RAG (the broader framing in the research literature) generalizes this further — the model can be trained or prompted to emit explicit critique tokens at multiple points, not just "was retrieval good enough" but also "does my draft answer actually follow from the context" — but the production-relevant idea for this chapter is the same one CRAG demonstrates cleanly: **critique before you commit to generating**, rather than only after.

**The trade-off.** At least one extra LLM call per query for the critique step (more, if a fallback retry fires), in exchange for a system that can recognize and route around its own retrieval failures instead of confidently generating from garbage context and hoping the "information not found" instruction catches it.

## 8. Agentic RAG, briefly

Step back and look at what sections 2 through 7 actually require at run time: deciding whether this query needs hybrid search or plain vector search, whether to re-rank, which query-transformation technique (if any) fits this question's shape, whether retrieved context passed a relevance critique or needs a retry with a different strategy. That's not a fixed sequence of steps anymore — it's a sequence of *decisions*, each conditioned on what happened at the previous step. A fixed LangChain chain (the `|`-piped structure DocuQuery itself uses) runs the same steps in the same order every time; it has no natural way to branch on "did the critique say yes or no" and loop back to retry.

That decision-making-at-each-step pattern is exactly what an **agent** is for (chapter 8's tool-calling agents) and exactly what **LangGraph** (chapter 9) is built to express cleanly: an explicit graph of nodes (retrieve, critique, re-rank, generate, fallback-to-web-search) and edges that branch conditionally based on a node's output, rather than a straight-line chain. Self-RAG/CRAG-style adaptive retrieval is, in practice, usually *implemented* as a LangGraph graph with a conditional edge right after the retrieval node — this chapter's section 7 pseudocode, with its `if verdict == "NO":` branch, is the simple version of exactly the branching logic LangGraph gives you a proper graph structure for. Chapter 15's agent-building material will return to this with the full graph implementation; for now, the thing worth carrying forward is the mental model: **advanced RAG, taken to its logical end, is an agent that happens to have retrieval as one of its tools**, not a fixed pipeline with extra steps bolted on.

## 9. Evaluating RAG systems — why this matters and is usually skipped

Here's the uncomfortable truth every technique above shares: you cannot tell, just by eyeballing a few example answers, whether adding hybrid search, re-ranking, HyDE, or anything else actually *improved* your system. A change might fix the one question you tested by hand while quietly making ten other questions worse — more noise in the context from a wider candidate set, a re-ranker tuned on the wrong domain demoting a genuinely good chunk, a query rewrite that drifts from the user's real intent. Without measurement, every tuning decision is a guess dressed up as an improvement.

This is standard software engineering discipline — you wouldn't ship a change to a payments system without tests proving it didn't break anything — but RAG evaluation is genuinely harder than a typical unit test, for one specific reason: **there usually isn't one exact correct string to match against.** "What is the maximum token expiration permitted?" can be correctly answered as "15 minutes," "no more than 15 minutes," or "15 minutes maximum" — a naive exact-match or substring check would either need to anticipate every valid phrasing or give up and call all three wrong. Evaluating RAG means evaluating *meaning and faithfulness*, not string equality, which is exactly why the field reaches for other LLMs as judges (section 12) rather than traditional assertions.

## 10. RAG evaluation dimensions, precisely defined

A RAG system has two moving parts — retrieval and generation — and a useful evaluation separates failures that are *retrieval's fault* from failures that are *generation's fault*, because the fix is different for each. That gives four core metrics:

- **Faithfulness (a.k.a. groundedness).** Does the generated answer actually follow from the retrieved context, or did the model add claims the context doesn't support? This catches hallucination *despite having relevant context in hand* — the model was given the right material and still said something it can't back up from it. Low faithfulness with good retrieval means the generation step, not the retrieval step, is the problem.
- **Answer relevance.** Does the generated answer actually address the question the user asked, independent of whether it's faithful to the context? An answer can be perfectly faithful to the retrieved context (every claim traceable to it) while still failing to actually address what was asked — faithful but off-topic, or faithful but incomplete.
- **Context precision.** Of the chunks that were retrieved, how many were actually relevant/useful for answering the question? Low context precision means the retriever is pulling in noise — it's the metric a re-ranker (section 3) is specifically trying to improve.
- **Context recall.** Of all the chunks in the whole document set that *would have been* relevant/useful, how many did retrieval actually surface? Low context recall means important information existed somewhere in the index but never made it into the candidate set at all — no amount of re-ranking or compression can fix this, because re-ranking and compression only operate on chunks that were already retrieved; recall failures require fixing retrieval itself (bigger `k`, hybrid search, query transformation, better chunking).

Precision and recall are both about retrieval quality; faithfulness and relevance are both about generation quality — a system can score well on one pair and badly on the other, and knowing which pair is failing tells you which half of the pipeline to go fix.

## 11. RAGAS framework, concretely

**RAGAS** ("RAG Assessment") is a popular open-source Python library built specifically to compute the four metrics above in an automated, repeatable way, typically using an LLM as the judge that scores faithfulness and relevance against the retrieved context and (where available) a human-written reference answer. The basic workflow: assemble an evaluation dataset where each row has a question, the contexts your system actually retrieved for it, the answer your system actually generated, and (for recall/accuracy checks) a ground-truth reference answer — then run RAGAS's standard metrics over that dataset.

```python
# Illustrative — RAGAS evaluation, not yet in the repo.
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

eval_rows = {
    "question": [
        "what is the maximum token expiration permitted for cross-vpc microservices?"
    ],
    "contexts": [
        [  # whatever DocuQuery's retriever actually returned for this question
            "Token expiration must not exceed 15 minutes.",
            "All cloud microservices ... must authenticate via mutual TLS (mTLS) ...",
        ]
    ],
    "answer": [
        # what DocuQuery's rag_chain actually generated
        "The maximum token expiration permitted is 15 minutes, per Section 4.2."
    ],
    "ground_truth": [
        "15 minutes."
    ],
}
eval_dataset = Dataset.from_dict(eval_rows)

results = evaluate(
    eval_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
print(results)  # e.g. {'faithfulness': 0.95, 'answer_relevancy': 0.91, ...}
```

Run this same evaluation dataset before and after adding re-ranking, or before and after switching embedding models, and you get an actual before/after number for each of the four dimensions — turning "I think this change helped" into "context precision went from 0.61 to 0.84, faithfulness was already high and stayed flat." That's the entire point: a real, repeatable answer to the question section 9 posed, in place of a guess.

**The trade-off.** RAGAS's metrics that use an LLM judge cost real API calls per evaluation row, and building a good evaluation dataset (realistic questions, accurate ground-truth answers) is nontrivial work up front — but it's work that pays for itself the moment you're making a second or third tuning decision, since every change after that point gets measured against the same yardstick instead of judged by feel.

## 12. LLM-as-judge, as a general evaluation pattern

RAGAS's metrics are a specific application of a more general pattern worth naming on its own: **LLM-as-judge** — using a (often stronger or more careful) LLM to score or compare outputs against a rubric, precisely because so many GenAI outputs (a generated answer, a summary, a rewritten paragraph) don't have one single correct string to match against the way a traditional unit test assertion does. Instead of `assert output == expected`, you prompt a judge model with something like "here is the question, here is the context, here is the generated answer — on a scale of 1 to 5, how well-grounded is this answer in the context?" and treat its score as the measurement.

This is genuinely useful and also genuinely imperfect — three known pitfalls worth taking seriously rather than overlooking:

- **Position bias.** When a judge is asked to compare two candidate answers side by side, it tends to systematically favor whichever one is shown *first* (or, less commonly, second), independent of actual quality. Mitigation: run the comparison both ways (A-then-B and B-then-A) and check whether the verdict flips.
- **Verbosity bias.** Judge models tend to rate longer answers as better, even when the extra length is padding rather than substance — a real risk if you're using LLM-as-judge to compare a verbose system against a terse one, since the terse one may actually be more useful to a real user despite scoring lower.
- **The judge's own blind spots.** An LLM judge inherits whatever gaps, biases, or confident-but-wrong tendencies the judge model itself has — a judge that's weak on a particular domain will misjudge faithfulness in that domain the same way it would misanswer questions in it directly. An LLM judge is a useful, scalable proxy for human judgment, not a perfectly neutral ground truth, and spot-checking its verdicts against actual human review periodically is how you catch it drifting.

Used with that honesty — as a scalable, imperfect proxy rather than an oracle — LLM-as-judge (and RAGAS's use of it specifically for RAG) is what makes it practical to evaluate hundreds of question/answer pairs automatically, instead of a human manually reading every single one.

## Quick recap

- **Hybrid search (vector + BM25)** — fixes exact-identifier queries (error codes, product codes) that pure semantic search underperforms on, by merging keyword-match scores with similarity scores.
- **Re-ranking (cross-encoder, two-stage retrieval)** — cheap vector search pulls a wide candidate set (top-20+), a slower cross-encoder that reads query and chunk *together* re-scores and trims to the true best few; fixes "the right chunk was retrieved but ranked too low."
- **Multi-query retrieval** — LLM generates several rephrasings of the question and retrieves for each, catching chunks that don't match the user's exact original wording.
- **HyDE** — embed a hypothetical LLM-generated *answer* instead of the user's *question*, because answers and questions are structurally dissimilar in embedding space even when about the same fact.
- **Query decomposition** — split one multi-part question into independent sub-questions, retrieve and answer each separately, then synthesize; fixes queries needing synthesis across unrelated topics.
- **Parent-document / small-to-big retrieval** — search over small, precise child chunks but hand the LLM their larger parent chunk for generation, resolving the "small chunks retrieve better but give less context" trade-off.
- **Contextual compression** — strip irrelevant portions out of each retrieved chunk before generation, cutting noise and token cost.
- **Self-RAG / CRAG** — critique retrieved context *before* generating ("is this actually good enough?"), triggering a reformulate-and-retry or fallback instead of relying on the LLM to notice bad context only at generation time.
- **Agentic RAG** — all of the above are naturally decisions in a branching graph, not a fixed chain; LangGraph (chapters 9/15) is the tool for building this as an explicit, adaptive pipeline.
- **Why evaluate at all** — without measurement, every tuning change (chunk size, embedding model, adding re-ranking) is a guess about whether it helped; RAG evaluation is harder than typical tests because answers rarely have one exact correct string.
- **Four evaluation dimensions** — faithfulness/groundedness (no unsupported claims), answer relevance (actually addresses the question), context precision (retrieved chunks were actually useful, not noise), context recall (didn't miss chunks that should have been retrieved).
- **RAGAS** — open-source library that computes all four metrics automatically, typically with an LLM judge, from a dataset of (question, retrieved contexts, generated answer, ground truth) rows.
- **LLM-as-judge** — the general pattern behind RAGAS's metrics: use a strong LLM to score outputs against a rubric when no single correct string exists; honest about its own pitfalls (position bias, verbosity bias, the judge's own blind spots), useful as a scalable proxy, not an oracle.
