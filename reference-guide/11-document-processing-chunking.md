# Document Processing & Chunking Strategies

## Where this fits in your GenAI journey

Chapter 10 showed you how embedding models turn text into vectors, and how a similarity search over those vectors is the engine behind retrieval. But that chapter quietly assumed you already had the "right" piece of text to embed. This chapter answers the question that sits just upstream of embedding: given a messy real-world PDF, text file, or HTML page, how do you turn it into the right-sized pieces in the first place? Everything here is grounded in your own data-ingestion and text-splitter notebooks and in `DocuQuery`'s real `load_and_split` function — Chapter 12 then takes these chunks and wires them into a full retrieval-augmented generation (RAG) pipeline.

## 1. Why you can't just embed an entire document as one vector

In Chapter 10 you saw that an embedding model takes a piece of text and compresses it into a single fixed-length vector — a list of a few hundred or a few thousand numbers that is supposed to represent the *meaning* of that text. That compression is the whole point: it's what lets you compare two pieces of text by comparing two vectors instead of reading both.

But compression has a cost. A single vector can only hold so much information. Feed it one sentence, and the vector can represent that sentence's meaning fairly precisely. Feed it an entire 50-page PDF, and the model still has to produce one vector — so it averages, in effect, across every topic, argument, table, and footnote in those 50 pages. The result is a "mushy average": a vector that's vaguely in the right neighborhood of the document's overall subject matter, but doesn't precisely represent *any specific part* of it.

This matters enormously for retrieval. Say a user asks a question whose answer lives in one specific paragraph on page 30 of that PDF. If the whole document is one embedding, that embedding is competing, as a single blurry summary, against other documents' single blurry summaries — the specific paragraph's content gets diluted into the other 49 pages' worth of signal and may not score as the best match at all, even though the exact answer is sitting right there in the source text.

The fix is to break documents into smaller, focused **chunks** before embedding — each chunk embedded as its own separate vector. A chunk that contains just that one relevant paragraph produces an embedding that closely represents *that paragraph specifically*, so a query about it can find it directly instead of fishing it out of a diluted whole-document average. Everything in the rest of this chapter is about how to produce good chunks.

## 2. Document loaders: getting raw files into a usable shape

Before you can split anything, you need to get the raw file — a PDF, a text file, a web page — into Python as text. LangChain's job for this step is handled by **document loaders**, and your own `4 - langchain/3.2-DataIngestion/3.2-DataIngestion.ipynb` notebook walks through several of them.

### What a `Document` object actually is

Every loader, regardless of source format, hands you back a list of LangChain `Document` objects. A `Document` has exactly two things on it:

- **`page_content`** — the actual extracted text.
- **`metadata`** — a dictionary of facts *about* that text: which file it came from (`source`), which page number it was on (`page`), and whatever else a given loader chooses to attach.

This matters more than it looks like at first glance. The `metadata` dictionary is what lets a RAG system cite its sources later — "this answer came from `attention.pdf`, page 6" — instead of just handing back an answer with no way to verify where it came from. You'll see exactly this idea, and an honest gotcha about it, in Section 9 below, grounded directly in `DocuQuery`'s `format_docs_with_sources` function.

### `TextLoader` — plain text files

The simplest case, used repeatedly across your notebooks:

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader('speech.txt')
text_documents = loader.load()
```

`.load()` returns a list containing one `Document` per file (a plain `.txt` file has no internal pages, so you get exactly one `Document`, with `metadata={"source": "speech.txt"}`). There's essentially no parsing risk here — the text file's content *is* the text, byte for byte.

### `PyPDFLoader` — PDF files

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('attention.pdf')
docs = loader.load()
```

This is the loader `DocuQuery` itself reaches for whenever a file ends in `.pdf`. Unlike the text loader, `PyPDFLoader` returns **one `Document` per page**, and each `Document`'s `metadata` includes which page number it came from (`metadata["page"]`) — this is exactly the page-level granularity that later lets a RAG answer say "see page 6" instead of just "see this PDF."

**The practical gotcha worth naming:** PDF text extraction is messier than it sounds. A PDF is fundamentally a format for describing where ink goes on a page, not a format for describing paragraphs and sentences — the "text" a loader extracts is reconstructed from a document that was never structured as a text stream in the first place. Concretely:

- **Multi-column layouts** can get their columns interleaved — the extractor may read left-to-right across the whole page width line by line, stitching together text from unrelated columns into nonsense sentences.
- **Tables** often lose their row/column structure entirely, turning into a jumble of numbers and labels with the spatial relationships (which number belongs to which column) gone.
- **Headers and footers** (page numbers, running titles) can get extracted as if they were body text, injecting junk fragments into the middle of your document stream.

None of this means `PyPDFLoader` is unusable — it's the right default for most PDFs, and it's exactly what both your notebooks and `DocuQuery` use. It just means that when retrieval quality looks oddly bad on a PDF-sourced document, "did the extraction mangle a table or column" is one of the first things worth checking, before you start blaming the embedding model or the splitter.

### Other loaders in your notebook

The same notebook also demonstrates:

- **`WebBaseLoader`** — scrapes a live web page, optionally scoped with `bs4.SoupStrainer` to just specific HTML elements (your example scopes it to `post-title`, `post-content`, and `post-header` classes on a blog post, so you don't drag in navigation bars and ads).
- **`ArxivLoader`** — pulls a paper directly from arXiv by its ID (your example fetches `1706.03762`, which happens to be the "Attention Is All You Need" transformer paper — the same paper your local `attention.pdf` is a copy of).
- **`WikipediaLoader`** — pulls Wikipedia articles by search query.

The pattern across all of them is identical: however specialized the source format, every loader's job is to produce that same list of `Document` objects with `page_content` and `metadata`, so everything downstream (splitting, embedding, storage) can work against one consistent interface regardless of where the text originally came from.

## 3. Chunking strategy #1: fixed-size character splitting

Your `3.3-Data Trnasformer/3.4-CharacterTextsplitter.ipynb` notebook introduces the simplest possible splitter, `CharacterTextSplitter`:

```python
from langchain_text_splitters import CharacterTextSplitter

text_splitter = CharacterTextSplitter(separator="\n\n", chunk_size=100, chunk_overlap=20)
text_splitter.split_documents(docs)
```

The idea is exactly as simple as it sounds: the splitter looks for occurrences of a **single specified separator** (here, `"\n\n"` — a blank line), and tries to build chunks of roughly `chunk_size` characters by joining text between separator occurrences, splitting again whenever accumulated text passes the target size.

**Its main weakness:** `CharacterTextSplitter` only knows about the one separator you gave it. If a chunk boundary needs to fall somewhere and there's no occurrence of that separator nearby, it will cut wherever the character count runs out — potentially right in the middle of a sentence, or even in the middle of a word. Concretely, imagine this text with `chunk_size=50` and a separator that doesn't appear nearby:

> `"The treaty was signed in 1919, ending the war that had consumed Europe for four years."`

A naive 50-character cut (no sentence-aware fallback) could produce:

- Chunk A: `"The treaty was signed in 1919, ending the war tha"`
- Chunk B: `"t had consumed Europe for four years."`

The word "that" is sliced into "tha" + "t" across the boundary. Any embedding computed on chunk A ends mid-word, and the sentence's actual meaning ("ending the war that had consumed Europe for four years") is split across two separately-embedded vectors, neither of which represents it fully. This is the core problem the next strategy was built to fix.

## 4. Chunking strategy #2: recursive character splitting

Your dedicated notebook, `3.3-Data Trnasformer/3.3-RecuriveCharactertextsplitter.ipynb`, introduces `RecursiveCharacterTextSplitter` — and this is also the exact splitter `DocuQuery` uses in production, in its real `load_and_split` function:

```python
# DocuQuery.py
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
return splitter.split_documents(docs)
```

Your notebook's own markdown cell states the intuition precisely: *"It tries to split on them in order until the chunks are small enough... This has the effect of trying to keep all paragraphs (and then sentences, and then words) together as long as possible."*

**The "recursive" part, precisely:** the splitter is handed a priority-ordered list of separators (`separators=["\n\n", "\n", " ", ""]`). It works through that list from the top:

1. First, it tries splitting the text on `"\n\n"` (a blank line — typically a paragraph break). This is the *most* semantically meaningful break available, so it's tried first.
2. If a resulting piece is **still larger than `chunk_size`**, the splitter doesn't give up — it recurses *into that oversized piece* and tries the *next* separator in the list, `"\n"` (a single newline — often a sentence or line break), to break that piece down further.
3. If a piece is *still* too big after that, it falls back to `" "` (a space), splitting on word boundaries.
4. And only as an absolute last resort — if a single "word" (really, a run of characters with no spaces, like a long URL or a run-on string) is still too big — does it fall back to `""`, which means splitting at any raw character position, exactly like `CharacterTextSplitter` would.

The effect is that the splitter tries hard, at every step, to preserve the largest semantically meaningful unit it can — a whole paragraph if that's small enough, otherwise a whole sentence, otherwise a whole word — only cutting mid-word as an absolute last resort. This is *why* `RecursiveCharacterTextSplitter` is the most commonly used default splitter for generic text: it gets you most of the quality benefit of being "sentence-aware" without needing any actual sentence-parsing logic — it's just trying separators in priority order.

Breaking down `DocuQuery`'s actual parameters:

- **`chunk_size=1000`** — the target maximum size of each chunk, measured in characters. The splitter tries to pack as much text as it can into each chunk without exceeding this, while still respecting the separator-priority rule above.
- **`chunk_overlap=200`** — how many characters of text at the end of one chunk are repeated at the start of the next chunk. Covered precisely in Section 5 below.
- **`separators=["\n\n", "\n", " ", ""]`** — the priority list described above. This is actually `RecursiveCharacterTextSplitter`'s *default* separator list already — `DocuQuery` passes it explicitly, but you'd get the same list even without passing it, which is a good sign of how sensible that default is for generic prose.

Note that your dedicated splitter notebook also runs this same splitter with different numbers for experimentation — `chunk_size=500, chunk_overlap=50` against the PDF, and `chunk_size=100, chunk_overlap=20` against the plain-text speech — which is worth remembering: these parameters are not fixed by the splitter class, they're a tuning choice you make per document (more on that in Section 8).

## 5. Chunk overlap, explained precisely

Why would you deliberately make chunks share text with their neighbors, rather than cutting them back-to-back with no repetition? Because even a splitter that respects paragraph and sentence boundaries can still end up putting a chunk boundary in a place where a single *idea* spans across it — one sentence finishes the thought that the previous sentence started, or a paragraph's concluding sentence depends on context from the paragraph before it. Without overlap, that idea gets split across two chunks and **neither chunk alone contains the full thought** — which hurts retrieval specifically when the information a query needs straddles that boundary.

Here's a concrete before/after. Take this short passage:

> `"The server rejects any request without a valid mTLS certificate. This policy applies to every internal microservice, with no exceptions for internal-only traffic."`

Suppose a chunk boundary needs to fall right after the first sentence.

**Without overlap** (clean, back-to-back cut):

- Chunk 1: `"The server rejects any request without a valid mTLS certificate."`
- Chunk 2: `"This policy applies to every internal microservice, with no exceptions for internal-only traffic."`

Now imagine a query like *"does the mTLS rule apply to internal traffic?"* Chunk 2 alone contains the word "policy" and "internal," but it has lost *what* the policy actually is (the mTLS certificate requirement) — that's only in Chunk 1. Depending on how the retriever scores things, Chunk 2 might not even be judged the best match, because on its own it's missing the specific technical term ("mTLS certificate") that makes it relevant.

**With overlap** (a window of text repeated at the start of the next chunk):

- Chunk 1: `"The server rejects any request without a valid mTLS certificate."`
- Chunk 2: `"...without a valid mTLS certificate. This policy applies to every internal microservice, with no exceptions for internal-only traffic."`

Now Chunk 2 contains enough of the preceding sentence to be self-contained — it carries both "mTLS certificate" *and* "internal microservice... no exceptions," so it can be matched and understood on its own, without needing Chunk 1 alongside it.

That's exactly what `chunk_overlap=200` does in `DocuQuery`'s real configuration: each new chunk starts by repeating roughly the last 200 characters of the chunk before it, so an idea that happens to fall near a boundary has a decent chance of appearing *whole* in at least one of the two overlapping chunks, even if it's partially duplicated in the other.

## 6. HTML and structured-format splitting

Plain character splitting — even the recursive, separator-priority version above — works on the assumption that the text is *prose*: sentences and paragraphs made of words. HTML and JSON are not prose; they're **structured formats**, where specific characters (`<`, `>`, `{`, `}`, `[`, `]`) carry syntactic meaning. If you ran a generic character splitter over raw HTML or JSON, it could easily cut a tag or a JSON object in half, producing a chunk that is not just less meaningful but actually *broken* — an unclosed `<div>` tag, or a JSON fragment with a dangling comma and no closing brace. That fragment is often worse than useless: it may embed to a near-meaningless vector, and if you ever tried to parse it back as HTML or JSON, it would fail outright.

This is why LangChain ships **structure-aware** splitters that understand the format they're cutting.

### `HTMLHeaderTextSplitter`

Your `3.3-Data Trnasformer/3.5-HTMLtextsplitter.ipynb` notebook demonstrates this directly against a small hand-written HTML document with nested headings (`<h1>Foo</h1>`, `<h2>Bar main section</h2>`, `<h3>Bar subsection 1</h3>`, and so on):

```python
from langchain_text_splitters import HTMLHeaderTextSplitter

headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
    ("h3", "Header 3"),
]

html_splitter = HTMLHeaderTextSplitter(headers_to_split_on)
html_header_splits = html_splitter.split_text(html_string)
```

Instead of counting characters, this splitter walks the HTML's actual element tree and splits at heading-tag boundaries — so a "Bar subsection 1" chunk is guaranteed to contain exactly the text under that `<h3>`, no more and no less, and every chunk's metadata records which headings it fell under (so a chunk retains the fact that it's part of "Bar main section," for instance). Your notebook also runs this against a *live* page (`split_text_from_url`, against a Stanford Encyclopedia of Philosophy article) — the same logic applies to real, messy web HTML, not just the hand-written example.

### `RecursiveJsonSplitter`

Your `3.3-Data Trnasformer/3.6-RecursiveJsonSplitter.ipynb` notebook does the equivalent for JSON:

```python
from langchain_text_splitters import RecursiveJsonSplitter

json_splitter = RecursiveJsonSplitter(max_chunk_size=300)
json_chunks = json_splitter.split_json(json_data)
```

As your notebook's own markdown explains, this splitter "traverses json data depth first and builds smaller json chunks. It attempts to keep nested json objects whole but will split them if needed to keep chunks between a min_chunk_size and the max_chunk_size." Crucially, it splits at object and array boundaries that JSON's own structure provides, rather than at arbitrary character offsets — so you don't end up with a chunk like `{"name": "Attent` with a severed string and a dangling quote. Your notebook also notes a sharp edge: "If the value is not a nested json, but rather a very large string the string will not be split" — meaning a single giant string value inside the JSON can still produce an oversized chunk, which is why the same notebook suggests composing `RecursiveJsonSplitter` with a `RecursiveCharacterTextSplitter` afterward if you need a hard cap on chunk size.

The common thread across both: when your data has real structure, let a splitter that understands that structure make the cut — it respects boundaries a generic character count has no way of seeing.

## 7. Semantic chunking — splitting by meaning, not by character count

Everything above splits based on where characters *happen to fall* — a paragraph break, a sentence end, a word boundary, an HTML tag, a JSON key. **Semantic chunking** is a fundamentally different approach: instead of asking "have I hit N characters yet," it asks "has the *topic* changed?"

The core idea: take a document, break it into sentences, and generate an embedding (Chapter 10's vectors) for each sentence individually. Then walk through the sentences in order and measure the semantic similarity (e.g., cosine similarity — covered in Chapter 10) between each sentence's embedding and the next one's. Two sentences that are part of the same train of thought tend to have embeddings that are close together (high similarity); when the text shifts to a genuinely different topic, the similarity between consecutive sentences tends to drop sharply. Semantic chunking places a chunk boundary exactly where that drop happens — so a chunk boundary lands at an actual shift in meaning, rather than at whatever character offset the running total happened to reach.

Illustrative pseudocode for the core idea (this is **not** in your `E:\GenAI` repo — it's included here because "Semantic Chunking" is a named line on your resume and it's worth understanding precisely what it means mechanically):

```python
# ILLUSTRATIVE — shows the core mechanism, not a drop-in implementation.

sentences = split_into_sentences(document_text)
sentence_embeddings = [embedding_model.embed(s) for s in sentences]

boundaries = []
similarity_threshold = 0.75  # tuned per use case

for i in range(len(sentences) - 1):
    sim = cosine_similarity(sentence_embeddings[i], sentence_embeddings[i + 1])
    if sim < similarity_threshold:
        # The topic shifted sharply between sentence i and i+1 — cut here.
        boundaries.append(i + 1)

chunks = build_chunks_from_boundaries(sentences, boundaries)
```

Notice the trade-off this implies: you now need to run the embedding model once per *sentence* just to decide *where* to cut — and then, after that, you still embed the final chunks a second time for storage in your vector database (the step Chapter 10 and Chapter 12 cover). That's strictly more embedding calls than any of the character-based splitters above, which need zero embedding calls to decide where to cut. For a large document corpus, that's a real, measurable increase in compute cost and latency at ingestion time.

What you get in return: for documents where topics shift *irregularly* — a long meeting transcript that jumps between agenda items at unpredictable intervals, a legal document whose clauses vary wildly in length, a research paper's discussion section — semantic chunking can produce chunks that line up with the document's actual argument structure, rather than chunks that cut a clause in half because it happened to land at character 1,000. For documents where structure is already fairly uniform (steady paragraph lengths, consistent formatting), the gain over `RecursiveCharacterTextSplitter` is often small enough that the extra embedding cost isn't worth it.

You don't have to hand-roll the pseudocode above — LangChain ships a ready-made implementation as `SemanticChunker`, in the `langchain_experimental` package:

```python
# ILLUSTRATIVE — langchain_experimental.text_splitter.SemanticChunker
from langchain_experimental.text_splitter import SemanticChunker

semantic_splitter = SemanticChunker(embedding)  # reuse an embedding model, e.g. DocuQuery's HuggingFaceEmbeddings
chunks = semantic_splitter.split_documents(docs)
```

It lives in `langchain_experimental` (rather than the stable `langchain_text_splitters` package your other splitters come from) because the API and the underlying heuristics are still evolving — worth knowing if you reach for it in a real project and want to pin a specific version.

## 8. Choosing chunk size in practice

Chapter 3 introduced the idea of a model's context window — a hard ceiling on how much text a model can take in at once — and Chapter 10 covered how embedding models compress text into vectors. Chunk size sits at the intersection of both constraints, and getting it wrong in either direction has a real cost:

**Too small**, and each chunk loses context. A fragment like `"...must not exceed 15 minutes."` on its own, without the preceding sentence about what has a 15-minute limit, conveys very little — an embedding of that fragment alone is a weak signal of what it actually documents. You also end up needing *more* chunks to cover the same document, which means more candidates competing at retrieval time and more opportunity for retrieval noise (irrelevant small fragments scoring deceptively well on a narrow lexical overlap).

**Too large**, and you're back to Section 1's mushy-average problem — a chunk big enough to span several distinct ideas produces an embedding that represents none of them precisely. There's also a second cost that's specific to generation time, not just retrieval: every chunk you retrieve gets stuffed into the LLM's prompt as context (Chapter 12 covers this wiring in full). A model's context window is finite, so large, unfocused chunks mean you're spending more of that limited budget on less-relevant filler per chunk, leaving less room for other retrieved context or for the model's own reasoning.

As a rough practical starting point, several hundred to around 1,000 characters (or a comparable number of tokens) is a common default — and that's exactly where `DocuQuery` lands, with `chunk_size=1000` and `chunk_overlap=200`. But the "right" number genuinely depends on the **document type**, not on some universal constant:

- **Dense, technical, or legal text** (contracts, security policies, API specs) tends to want *smaller* chunks — the information density per sentence is high, so even a few hundred characters can contain a complete, specific fact, and splitting too generously risks blending two unrelated clauses into one chunk.
- **Narrative prose** (articles, transcripts, general documentation) can tolerate *larger* chunks — ideas are spread across more words, so a slightly bigger window is more likely to capture a complete thought without diluting it.

The honest answer is: don't guess once and move on — test and measure. Try a couple of chunk sizes against a representative sample of your actual documents and actual queries, and look at whether retrieval actually surfaces the right chunk. Chapter 13's discussion of RAG evaluation gives you the concrete tools to make that measurement rigorous rather than a vibe check, but even informally eyeballing retrieved chunks against expected answers during development will catch the worst sizing mistakes before they reach production.

## 9. Document metadata and source attribution — tying it together

Section 2 flagged that `Document.metadata` is what eventually lets a RAG system cite its sources. For that to actually work, the metadata has to survive **every transformation step** in the pipeline — load, then split, then embed, then store, then retrieve — because dropping it at any single step breaks source attribution for everything downstream of that step, even if every other step handled it correctly.

The good news, grounded in your own code: LangChain's `RecursiveCharacterTextSplitter.split_documents(docs)` (used by both your notebook and `DocuQuery`) automatically carries each parent `Document`'s metadata forward onto every chunk it produces — so a chunk cut out of page 6 of `attention.pdf` still knows, in its own `metadata`, that it came from `attention.pdf`, page 6, even though it's now a small fragment of that page rather than the whole page. The same holds through `Chroma.from_documents(...)` in `DocuQuery`'s `create_vector_store` function — the vector store stores each chunk's metadata alongside its embedding, and a retriever's results come back as `Document` objects with that metadata intact.

Here's the honest catch, found by reading `DocuQuery`'s own code closely. Its source-formatting function is `format_docs_with_sources`:

```python
# DocuQuery.py — format retrieved document with source attribution
def format_docs_with_sources(docs):
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0)
        formatted.append(f"\n{doc.page_content}")
    return "\n\n----\n\n".join(formatted)
```

Look closely at what this function does with `source` and `page`: it reads both of them out of `doc.metadata` — the extraction line is correct, and the metadata genuinely is there, intact, all the way through load → split → embed → store → retrieve, exactly as described above. But the line that builds the actual formatted string, `formatted.append(f"\n{doc.page_content}")`, never references `source` or `page` at all. Both variables are computed and then silently discarded; only the raw chunk text reaches the LLM's prompt. The system prompt in `build_rag_chain` even instructs the model to "Always cite the source/page reference given in the context" — but the context it receives never actually contains that reference, so the model has nothing to cite from.

This is exactly the kind of thing worth internalizing as a general lesson, not just a one-off bug: metadata propagation through a custom pipeline is easy to get right at every *structural* step (loaders attach it, splitters forward it, vector stores persist it) and still lose at the very last, seemingly trivial step of formatting the final string that actually reaches the model. The fix here would be a one-line change — `formatted.append(f"[Source: {source}, page: {page}]\n{doc.page_content}")` — but the broader habit worth keeping is to check, specifically, whether metadata actually appears in whatever text block you hand to the LLM, not just whether it's present somewhere earlier in the pipeline. For a system that needs to be verifiable — and given a compliance-platform background, being able to show exactly which source document and page backs a given answer is often not a nice-to-have but a requirement — that last step is where source attribution either actually works or only looks like it does.

## Quick recap

- **Embedding a whole document as one vector** produces a "mushy average" that doesn't precisely represent any specific part of it — this is why documents must be split into smaller chunks before embedding.
- **`Document` objects** (`page_content` + `metadata`) are LangChain's universal unit of loaded text; `metadata` (source file, page number) is what eventually enables source citation.
- **`TextLoader`** loads plain text as one `Document`; **`PyPDFLoader`** loads a PDF as one `Document` per page, with a real-world gotcha: multi-column layouts, tables, and headers/footers can get mangled during extraction.
- **`WebBaseLoader`, `ArxivLoader`, `WikipediaLoader`** show the same `Document`-producing interface applied to web pages, arXiv papers, and Wikipedia articles.
- **`CharacterTextSplitter`** splits on one fixed separator at a fixed character count — simple, but can slice a sentence or word in half if no separator falls near the cut point.
- **`RecursiveCharacterTextSplitter`** tries a priority-ordered list of separators (`["\n\n", "\n", " ", ""]`), recursing to the next separator only when a piece is still too big — preserving paragraphs, then sentences, then words, as long as possible; this is why it's the standard default, and it's exactly what `DocuQuery` uses with `chunk_size=1000, chunk_overlap=200`.
- **Chunk overlap** (e.g., 200 characters) repeats a window of text between neighboring chunks so an idea that straddles a chunk boundary still appears whole in at least one chunk, rather than being split across both with neither containing the full thought.
- **`HTMLHeaderTextSplitter`** and **`RecursiveJsonSplitter`** are structure-aware splitters that cut HTML at heading-element boundaries and JSON at object/array boundaries, avoiding the broken, invalid fragments a generic character splitter would produce on structured formats.
- **Semantic chunking** embeds consecutive sentences and places chunk boundaries where sentence-to-sentence similarity drops sharply (a topic shift), producing meaning-aligned chunks at the cost of extra embedding calls just to decide where to cut; LangChain's `SemanticChunker` (`langchain_experimental`) is the ready-made implementation.
- **Chunk size** is a trade-off: too small loses context and increases retrieval noise; too large recreates the mushy-average problem and wastes LLM context-window budget on unfocused content — several hundred to ~1,000 characters is a common starting point, but the right size depends on document type and should be tested, not guessed.
- **Metadata must survive every pipeline step** (load → split → embed → store → retrieve) to enable source attribution; `DocuQuery`'s `format_docs_with_sources` shows a real, easy-to-miss failure mode — extracting `source`/`page` from metadata correctly but then never actually including them in the text block sent to the LLM.
