# AI Agents & Multi-Agent Systems

## Where this fits in your GenAI journey

Chapter 8 gave you one agent with three tools — your `0- PROJECTS\MCP\mcp_client.py`, where a single `ChatGroq` model decides whether to call `weather_tool`, `math_tool`, or `db_tool`, and Chapter 9 gave you LangGraph, the building blocks for custom single-workflow graphs. This chapter asks the next question: what happens when "one agent, however many tools" stops being the right shape, and you need several agents — each with its own focus — cooperating on a single request? We'll use your own MCP project as the running example throughout, because the jump from "one agent, three tools" to "three agents, one tool each, plus a coordinator" is the entire conceptual leap this chapter is about.

## 1. What actually makes something an "agent"

The word "agent" gets used loosely enough in GenAI marketing that it's worth pinning down precisely before going further, because the rest of the chapter depends on the definition holding.

An **agent** is a system that:

1. **Perceives** some input or state of its environment (a user's question, a tool's output, a file's contents).
2. **Reasons** about what to do next — usually via an internal loop that decides between "answer now" and "take an action first."
3. **Acts**, usually by calling a tool, to change or query its environment.
4. Does steps 1–3 **iteratively and autonomously**, across multiple steps, without a human in the loop directing each individual step.

That fourth point is the one that actually separates an agent from "just an LLM call." A single `model.invoke(prompt)` — even a very good one, even one answering a hard question — perceives input and produces output, but it does not reason about *what to do*, it does not *act* on anything beyond generating text, and there is no loop: it runs once and stops. It is not an agent by this definition, no matter how impressive the one response is.

Your `mcp_client.py` crosses that line the moment `llm_with_tools.invoke(messages)` comes back with `tool_calls` populated. At that point the system is no longer just generating text — it has decided, on its own, that it needs to *do* something (call `weather_tool`, say), it does it, it observes the result (`tool_output`), and it loops back to the model with that observation to decide what happens next. Even in its current two-turn form (decide → act → final answer), that's already an agent, not a single call. A more elaborate agent might repeat that decide-act-observe cycle five or ten times before concluding — the defining feature is the loop running under the model's own control, not a fixed number of steps.

## 2. The ReAct loop, revisited

Chapter 4 introduced ReAct (**Re**ason + **Act**) as a prompting pattern; here it's worth restating crisply as the foundational *agent* pattern, because nearly everything else in this chapter is a variation on it.

ReAct is a repeating cycle:

```
Thought: I need to know the current weather in Bangalore before I can answer.
Action: call weather_tool(city="Bangalore")
Observation: "Weather in Bangalore: 24 celsius, Partly cloudy"
Thought: I now have what I need to answer the user.
Final Answer: It's 24°C and partly cloudy in Bangalore right now.
```

Thought → Action → Observation, repeated as many times as needed, until the model decides it has enough information to stop and emit a Final Answer instead of another Action. Chapter 8's tool-execution loop is exactly this pattern with the "Thought" step implicit inside the model's reasoning rather than printed as text: `ai_message.tool_calls` *is* the Action, `tool_output` *is* the Observation, and the loop in `run_agent()` keeps going (in a fuller implementation than the current two-turn version) until a response comes back with no further tool calls — the model's way of saying "Final Answer."

The key property of pure ReAct: the agent decides **one step at a time**, reactively, re-reasoning from scratch after every observation. It never commits to a multi-step plan in advance — it just asks "given everything I know right now, what's the single next best thing to do?"

## 3. Plan-and-Execute: an alternative to deciding one step at a time

Plan-and-Execute flips the order of commitment. Instead of reasoning out one step, acting, observing, and only then reasoning about the next step, a Plan-and-Execute agent front-loads the reasoning: it first produces a **complete multi-step plan**, then works through that plan executing each step, and only re-plans if a step fails or reveals something that invalidates the rest of the plan.

Concretely, where ReAct would reason turn-by-turn, Plan-and-Execute would produce something like:

```
Plan:
1. Query the database for all candidates assessed in the last 30 days.
2. For each candidate location, fetch current weather (irrelevant here, but illustrating structure).
3. Compute the pass-rate percentage via the math tool.
4. Summarize findings into a short report.
```

...and then execute steps 1 through 4 in order, substituting a fresh sub-plan for the remaining steps only if something along the way breaks the assumptions the plan was built on (step 1 returns zero rows, say, which makes step 3's percentage calculation meaningless).

**The trade-off, stated plainly:** planning ahead gives you efficiency and coherence on tasks that genuinely decompose into known sub-steps — you're not re-deriving "what should I do next" from scratch at every turn, and the plan itself is a useful structure the agent (and you, reading the trace) can reason about as a whole. But it's less adaptive moment-to-moment: if step 2 of a 5-step plan returns something totally unexpected, a Plan-and-Execute agent has to notice the plan is now wrong and explicitly re-plan, whereas a pure ReAct agent never committed to steps 3–5 in the first place and simply reasons fresh from wherever it ended up. For tasks where you can mostly predict the shape of the work upfront (standard multi-step data pipelines, research tasks with a known structure), Plan-and-Execute tends to win. For tasks where each step's outcome genuinely changes what should happen next in ways you can't predict (open-ended troubleshooting, exploratory search), pure ReAct's willingness to reconsider everything after every observation tends to win.

Neither pattern requires multiple agents — both are usually implemented as a single agent's internal strategy. They matter here because once you move to multiple agents (next section), each individual agent still has to pick one of these two strategies internally, *and* the orchestrator coordinating them is itself making a similar reactive-vs-planned choice about how to sequence the specialists.

## 4. Why multiple agents instead of one agent with more tools

Here's the core question this chapter exists to answer, made concrete with your own project.

Your current `mcp_client.py` is **one agent, three tools**: a single `ChatGroq` model with one system prompt ("you are an agentic assistant with access to weather, math and database tools"), bound to `weather_tool`, `math_tool`, and `db_tool`. This works, and works well, for exactly the reason Chapter 8 built it that way: three tools is a small, manageable set, and one generalist system prompt can reasonably cover "pick the right tool and use it" across all three domains.

Now imagine this system needs to grow — it also needs to handle scheduling, send emails, query three more internal APIs, do multi-step financial forecasting, and format compliance reports. At some point, "one agent, N tools" starts to strain, for four concrete reasons:

**(a) One generalist prompt vs. several focused personas.** A single system prompt trying to cover weather lookups, SQL query construction, and compliance-report formatting equally well is a prompt fighting itself — tuning it to be stricter about SQL safety might make it overly cautious about a harmless weather lookup, and vice versa. Three **specialist agents** — a weather agent with a persona tuned purely around "fetch and summarize weather data," a finance/math agent tuned around "compute precisely, show your arithmetic, flag ambiguous units," and a database agent tuned around "only ever run read-only queries, validate schema assumptions before running" — can each have a system prompt written and tested for exactly its own narrow job, with no competing concerns.

**(b) Different models for different jobs.** Your weather and database lookups are simple, almost mechanical tool-calling decisions — a small, fast, cheap model is plenty. A hypothetical orchestrator deciding *which* specialist to call, and then synthesizing their combined outputs into one coherent answer, is doing harder reasoning and may be worth a stronger (and more expensive) model. One agent with three tools is stuck using one model for everything; three specialist agents under an orchestrator can mix and match — `openai/gpt-oss-120b` on Groq for the fast specialists, something more capable for the orchestrator — matching spend to the difficulty of each piece of reasoning.

**(c) Independent development.** If a database team owns the db agent, a platform team owns the weather agent, and each can iterate, test, and redeploy its own agent's prompt and tools without touching (or breaking) the others, that's a real organizational win once more than one person is working on the system — the same reason microservices appeal over one large monolith, applied to agents instead of services.

**(d) It scales better as capability count grows.** This is the sharpest practical reason. Every tool you bind to a single agent is something the model has to consider, on every single call, when deciding what to do — more tools means a longer tool-description list in context, more opportunity for the model to pick the wrong one, and a harder discrimination problem as tools start to overlap in purpose. One agent with 50 tools is unwieldy: the model has to weigh all 50 candidates every time, even when 47 of them are obviously irrelevant to the question at hand. Spread those same 50 tools across, say, 8 specialist agents (roughly 6 tools apiece) coordinated by an orchestrator that only has to pick *which specialist* is relevant — a much smaller, easier decision — and the per-call reasoning burden drops sharply at every level of the system.

None of this is a criticism of your current MCP project — three tools is comfortably within the range where one agent is the right call, and nothing about the system needs rebuilding today. It's the natural **next step** once (and if) the tool count or the organizational ownership grows past what one generalist agent and one system prompt can cleanly hold.

## 5. Multi-agent coordination patterns

Once you've decided you want more than one agent, there are a handful of standard shapes for how they talk to each other.

**Orchestrator / supervisor pattern.** One "manager" agent receives the user's request, decides which specialist agent (or agents) the request actually needs, delegates to them, collects their results, and synthesizes a final response. Mapped onto your project: an orchestrator agent receives "What's the weather in Bangalore and what's 15% of our monthly server cost?", recognizes this needs *both* the weather specialist and the finance specialist, calls each, and merges their two answers into one reply. This is the most common pattern in production systems, and the easiest to reason about and debug, because there's always one place — the orchestrator — where the "who does what" decision is made explicit.

**Sequential / pipeline pattern.** Agent A's output feeds directly into Agent B's input, which feeds into Agent C — a fixed pipeline, not a dynamic delegation decision. Imagine a compliance-reporting pipeline: a database agent pulls raw records, a finance agent computes the derived figures, and a formatting/writer agent turns those figures into a report — always in that order, with no branching decision about which agent runs. Pipelines are simpler than orchestration when the sequence of work genuinely never varies.

**Peer-to-peer / debate pattern.** Multiple agents interact directly with each other rather than through a central coordinator — one agent's output becomes another's input, and vice versa, often several rounds, e.g. two agents critiquing and refining each other's draft answer, or a structured "debate" where two agents argue opposing positions and a judge (or one of the agents) decides the better-reasoned answer. This is notably less common in production — it's expensive (every round is more LLM calls) and harder to bound (how many rounds before you stop?) — but it shows up in research and in complex-reasoning use cases where the extra back-and-forth measurably improves answer quality (e.g., catching a flawed first answer through adversarial critique).

For most backend engineering use cases, including anything that would grow out of your MCP project, the orchestrator pattern is the right starting point — it's the one that maps most directly onto "a request comes in, something needs to decide how to handle it, something needs to combine the results," which is the shape nearly all real request-handling systems already have.

## 6. Building a multi-agent system with LangGraph

Chapter 9 built `StateGraph` workflows node by node; a multi-agent orchestrator is the same vocabulary — state, nodes, conditional edges — just with each specialist node being its own mini-agent instead of a single plain function. Here's the orchestrator pattern from Section 5, grounded directly in your weather/math/db tools, illustrated as a LangGraph graph:

```python
# Illustrative, runnable example — not yet present in E:\GenAI
import os
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

from mcp_server import get_current_weather, evaluate_math_expression, execute_database_query
from langchain_core.tools import tool

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


# 1. Shared graph state — carries the request and whichever specialist's answer resolves it.
class SupervisorState(TypedDict):
    request: str
    route: str      # "weather" | "math" | "db", decided by the supervisor node
    result: str      # the specialist's answer, filled in by whichever node runs


# 2. Each specialist is its own small create_agent-built agent, with its own
#    focused system prompt and exactly one tool — this is the "three specialist
#    agents instead of one agent with three tools" shift from Section 4, made real.
@tool
def weather_tool(city: str) -> str:
    """Get current weather for a given city."""
    return get_current_weather(city)

@tool
def math_tool(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return evaluate_math_expression(expression)

@tool
def db_tool(query: str) -> str:
    """Execute a read-only SQL query."""
    return execute_database_query(query)

fast_model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

weather_agent = create_agent(
    model=fast_model,
    tools=[weather_tool],
    system_prompt="You are a weather specialist. Only answer weather questions, using the weather tool.",
)
math_agent = create_agent(
    model=fast_model,
    tools=[math_tool],
    system_prompt="You are a precise calculation specialist. Always show the exact expression you evaluated.",
)
db_agent = create_agent(
    model=fast_model,
    tools=[db_tool],
    system_prompt="You are a read-only database specialist. Never attempt a write query.",
)


# 3. The supervisor node: a small routing decision, not a full agent loop.
def supervise(state: SupervisorState) -> dict:
    decision = fast_model.invoke(
        "Classify this request as exactly one word: 'weather', 'math', or 'db'.\n"
        f"Request: {state['request']}"
    ).content.strip().lower()
    for option in ("weather", "math", "db"):
        if option in decision:
            return {"route": option}
    return {"route": "math"}  # fallback


def route_to_specialist(state: SupervisorState) -> Literal["weather", "math", "db"]:
    return state["route"]


# 4. Each specialist node calls its own agent and writes the result back into shared state.
def run_weather(state: SupervisorState) -> dict:
    out = weather_agent.invoke({"messages": [{"role": "user", "content": state["request"]}]})
    return {"result": out["messages"][-1].content}

def run_math(state: SupervisorState) -> dict:
    out = math_agent.invoke({"messages": [{"role": "user", "content": state["request"]}]})
    return {"result": out["messages"][-1].content}

def run_db(state: SupervisorState) -> dict:
    out = db_agent.invoke({"messages": [{"role": "user", "content": state["request"]}]})
    return {"result": out["messages"][-1].content}


# 5. Wire it together: supervisor decides, conditional edge routes, specialist runs, done.
graph = StateGraph(SupervisorState)
graph.add_node("supervise", supervise)
graph.add_node("weather", run_weather)
graph.add_node("math", run_math)
graph.add_node("db", run_db)

graph.add_edge(START, "supervise")
graph.add_conditional_edges("supervise", route_to_specialist, {
    "weather": "weather",
    "math": "math",
    "db": "db",
})
graph.add_edge("weather", END)
graph.add_edge("math", END)
graph.add_edge("db", END)

app = graph.compile()

result = app.invoke({"request": "What is the current weather in Bangalore?"})
print(result["result"])
```

This is the exact same `weather_tool` / `math_tool` / `db_tool` your `mcp_client.py` already defines, just regrouped: instead of one agent weighing all three tools on every call, a cheap routing decision (`supervise`) picks one of three *agents*, each of which only ever sees its own single tool and its own tuned system prompt. For a request that genuinely needs more than one specialist (Section 5's "weather and finance" example), you'd extend the conditional edge to allow fanning out to multiple specialist nodes and add a final "synthesize" node that merges their results — the orchestrator pattern in full.

## 7. CrewAI: a dedicated multi-agent framework

LangGraph gives you the raw building blocks — you wire the state, nodes, and edges yourself, as the example above shows. **CrewAI** is a framework built specifically *for* multi-agent systems, offering a higher-level vocabulary so you don't hand-assemble the orchestration graph every time. It's organized around three concepts:

- **Agent** — defined not just by a system prompt, but by a `role`, a `goal`, and a `backstory` (a persona description that shapes how it reasons and communicates). This is a more structured, opinionated way of writing what Section 4 called a "focused system prompt per specialist."
- **Task** — a discrete unit of work assigned to a specific agent, with an expected output.
- **Crew** — a team of agents working through a set of tasks, either in a fixed sequence or coordinated by a manager agent that delegates — i.e., CrewAI has the pipeline pattern and the orchestrator pattern from Section 5 built in as configuration options, rather than things you assemble by hand.

Illustrative only — CrewAI is not in your repo today:

```python
# Illustrative CrewAI example — new framework, not yet in E:\GenAI
from crewai import Agent, Task, Crew, Process

weather_agent = Agent(
    role="Weather Specialist",
    goal="Provide accurate, current weather information for any city asked about",
    backstory="You are a meteorology-focused assistant that only deals with weather lookups.",
)

finance_agent = Agent(
    role="Finance Specialist",
    goal="Perform precise financial and mathematical calculations",
    backstory="You are a careful analyst who always shows the exact calculation performed.",
)

db_agent = Agent(
    role="Database Specialist",
    goal="Answer questions using read-only database queries only",
    backstory="You are a cautious data engineer who never runs a write query.",
)

weather_task = Task(
    description="Look up the current weather in Bangalore and summarize it in one sentence.",
    expected_output="A one-sentence weather summary.",
    agent=weather_agent,
)

cost_task = Task(
    description="Calculate the annual server cost for 12 nodes at $48/month plus a 15% maintenance fee.",
    expected_output="The total annual cost as a number, with the calculation shown.",
    agent=finance_agent,
)

crew = Crew(
    agents=[weather_agent, finance_agent, db_agent],
    tasks=[weather_task, cost_task],
    process=Process.sequential,   # or Process.hierarchical for a manager-delegation pattern
)

result = crew.kickoff()
print(result)
```

What CrewAI buys you over hand-rolled LangGraph: you describe *what each agent is* (role/goal/backstory) and *what work needs doing* (tasks), and the framework handles the mechanics of running agents in sequence or under a manager — less boilerplate for the common orchestrator and pipeline shapes, at the cost of less fine-grained control over the exact control flow than LangGraph gives you.

## 8. AutoGen, briefly

**AutoGen** (from Microsoft) is another notable multi-agent framework, with a different organizing idea than CrewAI's roles-and-tasks: it's fundamentally **conversational**. Agents interact by exchanging messages with each other in a structured back-and-forth, closer to the peer-to-peer pattern from Section 5 than to a fixed pipeline. Its most distinctive feature is first-class support for a **user proxy agent** — an agent that represents a human in the conversation and can pause the exchange to ask for real human input or approval before letting the conversation continue. That makes AutoGen a natural fit when a multi-agent workflow needs a genuine human-in-the-loop checkpoint (e.g., "two agents have drafted a plan — a person must approve it before a third agent executes it") rather than running fully autonomously end to end.

That's deliberately as far as this chapter goes on AutoGen — enough to recognize the name and know roughly what it's for, at the same depth as the CrewAI overview above, not a second full worked example.

## 9. Choosing a multi-agent approach

A practical decision guide, roughly in order of how much control you want to give up for how much convenience you get back:

- **Need fine-grained custom control flow, comfortable writing more code** → LangGraph directly, as in Section 6. You get exact control over routing, state, retries, and how specialists are invoked.
- **Want a faster, higher-level way to define role-based agent teams** → CrewAI. Less code, less control, good fit when the shape of your problem is naturally "a team of named roles working through tasks."
- **Need rich human-in-the-loop conversational coordination** → AutoGen, particularly when a person needs to approve or redirect the conversation mid-flow.
- **Honestly — for a lot of real projects, a single well-designed agent with good tools (Chapter 8) is simpler to build, debug, and maintain than any multi-agent system.** This is worth stating plainly rather than burying as a footnote: multi-agent systems add real cost — more moving parts, more LLM calls, more places for things to go subtly wrong — and that cost needs to buy you something you actually need (genuine specialization, independent ownership, or a tool count that's grown past what one agent can reasonably weigh). Your current MCP project, with three tools and one clear owner, does not need to become three agents and an orchestrator just because this chapter exists. **Treat a single agent as the default, and multi-agent as something you reach for only once a genuine need for specialization or parallelism shows up** — not as the "more advanced" option you reach for because it's available. Multi-agent systems are a common place for GenAI projects to accumulate complexity nobody asked for; resist that pull deliberately.

## 10. Failure modes specific to multi-agent systems

Three things go wrong in multi-agent systems that don't exist (or barely exist) in a single-agent system, worth knowing before you build one:

- **Coordination overhead.** Every hop between agents — orchestrator to specialist, specialist back to orchestrator, orchestrator to the next specialist — is another LLM call, with its own latency and its own token cost. A request that a single agent could resolve in one or two model calls might take five or six hops through an orchestrator-plus-three-specialists system, and all of that adds up in both response time and API spend, for a result that may be no better.
- **Error propagation.** If one specialist agent hallucinates or makes a mistake — the db agent misreads a schema, the finance agent mis-parses a number — that wrong output becomes *input* to whichever agent consumes it next. A single agent's mistake stays contained to one bad answer; a multi-agent system's mistake can compound as it passes downstream, and by the time it reaches the final synthesized answer, it can be hard to tell the output was ever wrong, let alone *where* it went wrong.
- **Debugging difficulty.** Tracing *why* a multi-agent system produced a bad final answer means reconstructing several agents' worth of reasoning, in sequence, across however many hops the request took — which agent was called, what it was told, what it returned, and how the next agent interpreted that. This is exactly the problem LangSmith's tracing (Chapter 9) is built for: a multi-agent run shows up as a nested trace spanning every agent invocation, letting you walk through the chain hop by hop instead of guessing from the final answer alone. The more agents in the chain, the more valuable that tracing becomes — and the more painful it is to debug a multi-agent system without it.

## Quick recap

- **Agent vs. single LLM call** — an agent perceives, reasons, acts (via tools), and loops autonomously across multiple steps; a one-shot `model.invoke()` does none of the looping and isn't an agent by this definition.
- **ReAct loop** — Thought → Action → Observation, repeated until the model emits a Final Answer instead of another Action; the foundational agent pattern, already present in your `mcp_client.py`'s tool-call loop.
- **Plan-and-Execute** — generate the full multi-step plan up front, then execute (re-planning on failure); more efficient/coherent for predictable multi-step tasks, less adaptive moment-to-moment than pure ReAct.
- **Why multiple agents, not more tools** — focused per-specialist prompts, mixing cheap and strong models per agent, independent team ownership, and avoiding the "model weighs 50 tools every call" problem as capability count grows.
- **Orchestrator/supervisor pattern** — one manager agent delegates to specialists and synthesizes their results; the most common, easiest-to-debug shape.
- **Sequential/pipeline pattern** — a fixed A → B → C chain with no dynamic delegation decision.
- **Peer-to-peer/debate pattern** — agents interact directly (critique, refine, debate); powerful for reasoning quality, less common in production due to cost and unbounded rounds.
- **LangGraph multi-agent** — a supervisor node + conditional edges routing to specialist nodes, each specialist itself a small `create_agent`-built agent; same StateGraph vocabulary from Chapter 9, applied to coordinate rather than compute.
- **CrewAI** — a dedicated framework built around Agents (role/goal/backstory), Tasks, and Crews (sequential or manager-delegated); less code than hand-rolled LangGraph, less fine-grained control.
- **AutoGen** — Microsoft's conversational multi-agent framework; agents exchange messages, with first-class human-in-the-loop support via a user proxy agent that can pause for approval.
- **Choosing an approach** — LangGraph for custom control, CrewAI for fast role-based teams, AutoGen for conversational human-in-the-loop coordination, and a single well-designed agent (Chapter 8) as the honest default until specialization is genuinely needed.
- **Multi-agent failure modes** — coordination overhead (every hop is another LLM call), error propagation (one agent's mistake cascades into the next), and debugging difficulty (traced across several agents' reasoning, where LangSmith's tracing from Chapter 9 becomes essential rather than optional).
