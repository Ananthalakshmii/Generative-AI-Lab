# LangGraph & LangSmith

## Where this fits in your GenAI journey

Chapter 8 ended on a pointed observation: `create_agent` is not a separate framework bolted onto LangChain — it is a thin, convenient layer built *on top of* LangGraph, which is why your own `6-middleware.ipynb` already imports `langgraph.checkpoint.memory.InMemorySaver` directly, even though nothing in your repo has imported `langgraph` for its own sake yet. That's exactly the gap this chapter fills. LangGraph and LangSmith are genuinely new territory for `E:\GenAI` — no notebook builds a graph by hand or sets `LANGSMITH_TRACING` today — but you're not starting from zero: every idea here (state, nodes, tools, checkpointers) is something you've already been using through `create_agent`'s wrapper. This chapter just takes the wrapper off.

## 1. Why LangGraph exists — the limits of a simple agent loop

`create_agent`, from Chapter 8, gives you one fixed pattern: call the model, let it decide whether to call a tool, run the tool if it asked for one, feed the result back to the model, and repeat until the model stops asking for tools. That loop is genuinely enough for a large share of real agents — a support bot with a few lookup tools, a coding assistant with file and shell tools, anything where "the model decides" is the only branching logic you need.

But plenty of real workflows don't fit that one shape:

- **Multiple distinct steps with different logic**, not just "call a tool." A document-processing pipeline might need to extract text, classify its type, route to one of three different summarizers, then validate the summary — each step is custom Python, not a tool call the model chooses.
- **Conditional branching that isn't "pick a tool.​"** In a RAG pipeline: *if the retrieved documents are irrelevant, rewrite the query and search again; otherwise move on to generation.* That's a decision about which step runs next, not a tool the model invokes.
- **Loops with exit conditions** — "keep refining this draft until a quality check passes, up to 3 attempts" — a cycle, not a straight line.
- **Human-in-the-loop approval steps** — pause before a high-stakes action (sending an email, placing an order) and wait for a person to say "go ahead."
- **Multiple cooperating agents** (Chapter 15) — a researcher agent handing off to a writer agent handing off to a critic agent, each with its own state and tools.

`create_agent`'s loop can't express any of these directly, because it only has one shape to offer. LangGraph is the answer: instead of being handed one fixed pattern, you get the *building blocks* — nodes, edges, shared state, conditional routing, cycles, checkpoints — and you assemble whatever workflow your problem actually needs. `create_agent`'s loop, in fact, is just one particular small graph that LangChain built for you using these same building blocks; this chapter shows you the blocks themselves.

## 2. The core mental model: a graph of nodes and edges, with shared state

Strip away the terminology and LangGraph is a flowchart you can execute. If you've ever sketched boxes and arrows on a whiteboard before building a complicated feature — "first validate the input, then branch depending on the type, then either path A or path B, then merge back into a final step" — LangGraph lets you build *that exact diagram* as real, running code, where every box is an actual Python function.

Three pieces make up that diagram:

- **State** — a single shared object that flows through the whole graph, carrying whatever information matters: the user's question, intermediate results, a running list of messages, a counter, a flag. In LangGraph, state is most commonly defined as a `TypedDict` (a plain dictionary with a fixed, type-annotated shape) or a Pydantic model. Every node reads from this state and returns the fields it wants to update.
- **A node** — a plain Python function that does one unit of work. It receives the current state and returns a dictionary of the fields it's changing. A node can call an LLM, call a tool, run a regex, hit a database — anything a normal function can do. Nothing about "being a node" restricts what's inside it.
- **An edge** — a connection saying "after this node finishes, run that node next." A **conditional edge** is the branching version: instead of always going to the same next node, it runs a small routing function that inspects the current state and returns the *name* of whichever node should run next. That routing function is where "if the documents are irrelevant, reformulate the query" lives — it's just an `if` statement that returns a string.

That's the entire vocabulary. Everything else in LangGraph — cycles, checkpoints, human-in-the-loop, multi-agent systems — is this same vocabulary used more elaborately.

## 3. A complete, minimal, runnable example

Here's a small, genuinely runnable graph with three logical steps: classify whether a question needs a search, route to either a "search" node or a "direct answer" node, and have both paths converge on a final "respond" node. This is illustrative code for practice outside your existing notebooks — it would slot naturally as a new file under something like `E:\GenAI\9 - LangGraph\1-basics.ipynb`, following the `.env` + `python-dotenv` pattern your repo already uses.

```python
# Illustrative, runnable example — not yet present in E:\GenAI
import os
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

model = ChatGroq(model="openai/gpt-oss-120b")


# 1. Define the shared state schema. Every node reads and writes this shape.
class GraphState(TypedDict):
    question: str   # the user's original question
    route: str       # "search" or "direct", decided by the classify node
    answer: str       # the final answer text


# 2. Define each node as a plain function: (state) -> dict of updates.
def classify(state: GraphState) -> dict:
    """Decide whether this question needs a search step or can be answered directly."""
    prompt = (
        "Does answering this question require looking up current or external "
        "information, or can it be answered from general knowledge alone?\n"
        f"Question: {state['question']}\n"
        "Reply with exactly one word: 'search' or 'direct'."
    )
    decision = model.invoke(prompt).content.strip().lower()
    return {"route": "search" if "search" in decision else "direct"}


def search_step(state: GraphState) -> dict:
    """Stand-in for a real retrieval or web-search tool call (Chapter 10 builds the real thing)."""
    fake_results = f"[search results for: {state['question']}]"
    return {"answer": f"Based on search results: {fake_results}"}


def direct_step(state: GraphState) -> dict:
    """Answer straight from the model, with no extra lookup step."""
    response = model.invoke(state["question"])
    return {"answer": response.content}


def respond(state: GraphState) -> dict:
    """Both branches land here before the graph ends — a single place to format the final output."""
    return {"answer": f"Final answer: {state['answer']}"}


# 3. The conditional edge function: inspects state, returns the NAME of the next node.
def route_question(state: GraphState) -> Literal["search_step", "direct_step"]:
    return "search_step" if state["route"] == "search" else "direct_step"


# 4. Wire the graph together.
builder = StateGraph(GraphState)

builder.add_node("classify", classify)
builder.add_node("search_step", search_step)
builder.add_node("direct_step", direct_step)
builder.add_node("respond", respond)

builder.add_edge(START, "classify")                       # entry point
builder.add_conditional_edges("classify", route_question)  # branch after classify
builder.add_edge("search_step", "respond")                 # both branches converge
builder.add_edge("direct_step", "respond")
builder.add_edge("respond", END)                           # exit point

graph = builder.compile()

# 5. Invoke it like any other LangChain runnable: pass in the initial state.
result = graph.invoke({"question": "What is the capital of France?", "route": "", "answer": ""})
print(result["answer"])
```

Walking through what actually happens: `graph.invoke(...)` starts at `START`, which `add_edge` wired to `classify`. `classify` calls the model, decides `"direct"` (no search needed for this question), and returns `{"route": "direct"}` — LangGraph merges that into the shared state automatically. Control then reaches the conditional edge: `route_question` reads `state["route"]`, sees `"direct"`, and returns the string `"direct_step"`, so that node runs next. `direct_step` answers the question and returns `{"answer": ...}`. Both branches were wired to `respond`, so `respond` runs, reformats the answer, and the edge to `END` stops execution. The final `result` dictionary is the complete state after every update — in this case, you read `result["answer"]`.

Notice `START` and `END` are LangGraph's special sentinel nodes marking the entry and exit points of the graph — every graph needs exactly one wiring from `START` and at least one path that eventually reaches `END`.

## 4. Cycles and loops in a graph

An LCEL chain (Chapter 7) is a strictly linear pipe: step 1 into step 2 into step 3, no way to go backward. A LangGraph graph has no such restriction — an edge is free to point from a later node back to an earlier one, turning the graph into a loop.

This is what makes patterns like "keep retrying until a quality check passes" or an explicit ReAct loop (Chapter 4's reasoning-then-acting prompting pattern) possible to build by hand, instead of relying on `create_agent`'s built-in loop. Conceptually, you'd add a `generate` node, a `check_quality` node, and a conditional edge after the check that either routes back to `generate` (if the check failed and a retry budget remains) or forward to `END` (if it passed, or retries ran out):

```python
# Illustrative sketch of a retry loop — not a complete runnable program
class RefineState(TypedDict):
    draft: str
    attempts: int
    approved: bool

def generate(state: RefineState) -> dict:
    new_draft = model.invoke(f"Write a draft. Previous attempt: {state['draft']}").content
    return {"draft": new_draft, "attempts": state["attempts"] + 1}

def check_quality(state: RefineState) -> dict:
    verdict = model.invoke(f"Is this draft good enough? Reply yes/no.\n{state['draft']}").content
    return {"approved": "yes" in verdict.lower()}

def should_retry(state: RefineState) -> Literal["generate", "__end__"]:
    if state["approved"] or state["attempts"] >= 3:
        return "__end__"
    return "generate"   # <-- the backward edge: loops back to an earlier node

builder = StateGraph(RefineState)
builder.add_node("generate", generate)
builder.add_node("check_quality", check_quality)
builder.add_edge(START, "generate")
builder.add_edge("generate", "check_quality")
builder.add_conditional_edges("check_quality", should_retry)
graph = builder.compile()
```

The `attempts` counter living in shared state is what keeps this loop from running forever — the conditional edge checks it on every pass. This is the same structural idea behind the ReAct pattern: "reason, act, observe, repeat until the model says it's done" is a cycle, and building it explicitly in LangGraph means you can see, log, and limit every iteration yourself, rather than trusting it to `create_agent`'s internal loop.

## 5. Checkpointing and persistence

A **checkpointer** is the mechanism that saves a graph's state after each step — the very same mechanism your own `6-middleware.ipynb` already touches through `langgraph.checkpoint.memory.InMemorySaver`, just previously hidden behind `create_agent`. Here it's explicit:

```python
# Illustrative — attaching a checkpointer to the graph from Section 3
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "conversation-1"}}
result = graph.invoke({"question": "...", "route": "", "answer": ""}, config=config)
```

The `thread_id` is just a key identifying one particular run/conversation — the same `thread_id` across multiple `invoke` calls resumes the same saved state rather than starting fresh. `InMemorySaver` keeps checkpoints in process memory (gone when the process exits) — fine for local practice, but production systems swap in a persistent backend (LangGraph ships Postgres and SQLite checkpointer implementations) so state survives restarts.

This one mechanism unlocks three distinct things:

- **Resuming after a crash.** If the process dies mid-graph, a persistent checkpointer means you haven't lost the run — invoke again with the same `thread_id` and LangGraph picks up from the last completed step instead of from scratch.
- **Pausing for human approval and resuming later** (more in Section 6) — the graph can genuinely stop, with its exact state saved, and continue hours or days later once a person responds.
- **Time-travel debugging** — because every step's state is saved as its own checkpoint, you can list a thread's checkpoint history, pick an earlier one, and re-run the graph forward from that specific point to see what would have happened with a different input at that step. That turns "why did the agent end up here" from a guessing game into something you can literally rewind and replay.

## 6. Human-in-the-loop, briefly

Some actions are too high-stakes to let an agent execute unsupervised — sending an email, executing a financial transaction, deleting a production resource. A simple `create_agent` loop has no clean place to insert "stop and ask a human first": once the model decides to call a tool, it calls it.

LangGraph solves this because a graph genuinely can pause mid-run — a node can call an `interrupt()` function that halts execution right there, with the checkpointer saving exactly where things stopped. The graph stays paused, potentially for a long time, until something external — a person clicking "approve" in a UI, a webhook — provides the missing input, at which point the graph resumes from that exact node with the approval included in state. Conceptually:

```python
# Illustrative sketch — the shape of a human-in-the-loop pause, not a full program
from langgraph.types import interrupt

def send_email_node(state: EmailState) -> dict:
    approval = interrupt({"action": "send_email", "to": state["recipient"], "body": state["draft"]})
    if not approval["approved"]:
        return {"status": "cancelled"}
    # ... actually send the email ...
    return {"status": "sent"}
```

The key point isn't the exact API — it's that this is only possible because the graph's state is checkpointed. Pausing indefinitely and resuming later requires somewhere durable to pause *to*, and that's precisely what Section 5's checkpointer provides.

## 7. When to reach for LangGraph vs. plain `create_agent` vs. a plain LCEL chain

A simple decision guide, tying together Chapters 7, 8, and this chapter:

- **Linear, deterministic pipeline, no branching, no loops** — prompt into model into parser, always in that order → an **LCEL chain** (Chapter 7). It's the least machinery for the most common case.
- **"The model decides which tool(s) to call, in a loop, until it's done,"** and that single pattern genuinely covers your logic → **`create_agent`** (Chapter 8). You get tool calling, memory, and middleware with almost no boilerplate.
- **Custom control flow that doesn't fit either shape** — multiple distinct steps with different logic per step, conditional branching that isn't "pick a tool," cycles with exit conditions, human-in-the-loop pauses, multi-agent coordination (Chapter 15), or you need fine-grained control over exactly what's in state at every step → **LangGraph**, built from nodes, edges, and state directly.

A useful rule of thumb: start with the simplest tool that could work (chain, then `create_agent`), and only drop down to LangGraph once you can point at a specific requirement — "I need this to loop," "I need this to branch on something other than tool choice," "I need a human to approve this step" — that the simpler tool genuinely cannot express. Remember, too, that `create_agent` is already a small LangGraph graph under the hood, so reaching for LangGraph directly isn't a step outside the LangChain ecosystem — it's a step one level further down inside it.

## 8. LangSmith — observability for everything above

LangSmith is a platform, built by the same team behind LangChain, that automatically traces a run of a chain, agent, or graph: every prompt actually sent to the model, every raw model response, every tool call and what it returned, token counts, and latency, step by step — all captured with **zero changes to your chain/agent/graph code**. You don't instrument anything; you set a couple of environment variables (Section 9) and LangSmith intercepts the calls LangChain and LangGraph already make internally.

Why this matters specifically for everything this chapter just built: a plain `print()` statement or a log line was good enough back when a chain was three linear steps. Once you have a graph with branches, a loop that might run two or five times, and tool calls whose outputs feed back into later decisions, "what actually happened in this run" stops being something you can reconstruct from scattered print statements. You need to see, for one specific run: which path the conditional edge took and why, exactly what the model received and returned at each node, which tool got called with what arguments, how many loop iterations ran before exit, and where the time actually went. LangSmith's trace view shows exactly that, as a literal timeline of the run — it's the debugging tool this chapter's whole subject (branching, cycling, multi-step agentic workflows) makes necessary, not optional.

## 9. Setting up LangSmith, concretely

Your repo's `.env.example` at `E:\GenAI\.env.example` already has a LangSmith section, using LangSmith's original environment variable names:

```
LANGCHAIN_API_KEY=your_langchain_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=GenAI-Lab
```

LangSmith has since introduced shorter aliases for these same three settings, which newer docs and examples lead with:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=GenAI-Lab
```

Both naming schemes are read by the LangSmith SDK and do the same thing — `..._TRACING`/`..._TRACING_V2` turns tracing on, `..._API_KEY` is the credential from your LangSmith account, and `..._PROJECT` is just a label grouping traces together in the LangSmith UI (so your graph experiments show up separately from, say, Chapter 6's API experiments). Either set works; picking one and being consistent is what matters, and since your `.env.example` already defines the legacy names, the path of least friction is to keep using those unless you specifically want the newer aliases.

Wiring them in follows the exact pattern already used throughout your repo:

```python
# Illustrative — the same load_dotenv() pattern as every other notebook in E:\GenAI
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

# From here on, every chain, create_agent agent, or LangGraph graph you run
# in this process is automatically traced to your LangSmith project.
```

Nothing about `graph.invoke(...)` or `llm.invoke(...)` changes — once those environment variables are set before your chain/agent/graph code runs, LangSmith starts capturing every run, and you view them by logging into smith.langchain.com and opening the project named in `LANGCHAIN_PROJECT`/`LANGSMITH_PROJECT`.

## 10. LangSmith for evaluation, briefly

Tracing answers "what happened in this one run." LangSmith also supports **evaluation**: assembling a dataset of test inputs (and, optionally, expected outputs), running your chain/agent/graph against every input in that dataset, and scoring the results — either with a human reviewing each output, a rule-based check (does it contain the right answer, is it valid JSON), or an **LLM-as-judge**, where a separate model call grades each output against some rubric. This is how you turn "the agent felt worse after I changed that prompt" into an actual before/after number instead of a guess. Chapter 13 goes much deeper on this specifically for RAG evaluation, introducing RAGAS and metrics like faithfulness and context precision — this section is only the preview: LangSmith's evaluation tooling is the general-purpose version of that same idea, applicable to any chain, agent, or graph, not just RAG pipelines.

## Quick recap

- **LangGraph** — a library for building custom agentic/workflow logic as an explicit graph, for anything `create_agent`'s fixed call-model-then-maybe-call-tool loop can't express.
- **State** — a shared `TypedDict`/Pydantic object that flows through the graph; every node reads it and returns the fields it's updating.
- **Node** — a plain Python function doing one unit of work; can be anything a function can do, not just "call a tool."
- **Edge** — connects one node to the next; a **conditional edge** runs a routing function that inspects state and returns the name of the next node, enabling branching.
- **`StateGraph`** — the builder you construct with a state schema, add nodes to with `.add_node()`, wire with `.add_edge()`/`.add_conditional_edges()`, and turn into a runnable with `.compile()`.
- **`START`/`END`** — sentinel nodes marking a graph's entry and exit points.
- **Cycles** — unlike a linear LCEL chain, an edge can point backward to an earlier node, enabling retry loops and explicit ReAct-style loops with a tracked exit condition.
- **Checkpointer** (e.g. `InMemorySaver`, already used indirectly via `create_agent` in your `6-middleware.ipynb`) — saves graph state after each step, enabling crash recovery, pausing for later resumption, and time-travel debugging through checkpoint history.
- **Human-in-the-loop** — a node can `interrupt()` and pause the graph indefinitely, waiting for external approval before continuing; only possible because state is checkpointed.
- **Decision guide** — linear and deterministic → LCEL chain (Ch. 7); model decides tool calls in a loop → `create_agent` (Ch. 8); custom branching/cycles/human-in-the-loop/multi-agent → LangGraph.
- **LangSmith** — a tracing and observability platform from the LangChain team; captures every prompt, response, tool call, token count, and latency per step with no code changes, once a couple of environment variables are set.
- **`LANGSMITH_TRACING`/`LANGCHAIN_TRACING_V2`, `LANGSMITH_API_KEY`/`LANGCHAIN_API_KEY`, `LANGSMITH_PROJECT`/`LANGCHAIN_PROJECT`** — the environment variables that turn tracing on; your repo's `.env.example` already defines the legacy (`LANGCHAIN_*`) names, loaded the same `python-dotenv` way as every other credential in `E:\GenAI`.
- **LangSmith evaluation** — running a dataset of test inputs through your chain/agent/graph and scoring outputs (manually, by rule, or by LLM-as-judge); the general-purpose version of the RAG-specific evaluation (RAGAS) that Chapter 13 covers in depth.
