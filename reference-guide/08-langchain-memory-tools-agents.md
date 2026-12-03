# LangChain Memory, Tools & Agents

## Where this fits in your GenAI journey

Chapter 7 built your foundation in LCEL — chaining a fixed, predetermined sequence of steps (`prompt | model | parser`) where you, the developer, decide the order of operations ahead of time. This chapter is about what happens when you hand that decision to the model itself: giving it tools it can choose to call, messages it can use to remember a conversation, and a loop that keeps running until *it* decides it's done. Everything here is drawn from your own `6 - UpdatedLangchain\updatedlangchain\` notebooks and your `0- PROJECTS\MCP\mcp_client.py` script — code that is already running on your machine, not textbook theory.

One framing note before we start: this chapter documents the **current** LangChain agents API — `langchain.agents.create_agent`, which is built on top of **LangGraph** under the hood (LangGraph is the subject of Chapter 9). This is what your own "UpdatedLangchain" notebooks are actively using, and it is meaningfully different from the `AgentExecutor` / `initialize_agent` pattern that a lot of older LangChain tutorials and blog posts still teach. If you see `initialize_agent(...)` or `AgentExecutor.from_agent_and_tools(...)` in a video or article, know that it's the *deprecated* way of doing the same job `create_agent` does here — don't let it confuse you into thinking you're looking at a different concept.

## 1. Messages: the fundamental unit of conversation

Your `4-messages.ipynb` opens with the right framing, almost verbatim:

> Messages are the fundamental unit of context for models in LangChain. They represent the input and output of models, carrying both the content and metadata needed to represent the state of a conversation when interacting with an LLM.

A message is an object with three parts: a **role** (who is "speaking" — system, user/human, AI, or tool), **content** (the actual text, or multimodal data), and **metadata** (token usage, IDs, provider-specific extras). LangChain normalizes these into one consistent message type so your code doesn't change when you swap providers — the same four message classes work whether the underlying model is Groq's `gpt-oss-120b`, OpenAI, or anything else.

### The four message types

Your notebook names each one precisely:

- **`SystemMessage`** — "represents an initial set of instructions that primes the model's behavior. You can use a system message to set the tone, define the model's role, and establish guidelines for responses." It's never "sent" by a person — it's the instruction layer you, the developer, control.
- **`HumanMessage`** — "represents user input and interactions. They can contain text, images, audio, files, and any other amount of multimodal content." This is the actual end-user's turn.
- **`AIMessage`** — "represents the output of a model invocation. They can include multimodal data, tool calls, and provider-specific metadata." This is what the model sends back — and, as you'll see in Section 2, it can carry more than just text.
- **`ToolMessage`** — "represents the outputs of tool calls... used to pass the results of a single tool execution back to the model." Critically, this message doesn't come from the model or the user — it comes from *your code*, reporting back what a function actually returned.

### Text prompt vs. explicit message list

Your notebook shows both forms side by side. The simplest call is just a string:

```python
model.invoke("Please tell what is artificial intelligence")
```

This is a shortcut — LangChain wraps your string in a single implicit `HumanMessage` for you. Your notebook's own guidance on when this is appropriate:

> Use text prompts when:
> - You have a single, standalone request
> - You don't need conversation history
> - You want minimal code complexity

The explicit form is a list of message objects, which is what you need the moment a conversation has more than one turn or needs a system-level instruction:

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage("You are a poetry expert"),
    HumanMessage("Write a poem on artificial intelligence")
]

response = model.invoke(messages)
response.content
```

Your notebook also demonstrates something worth calling out explicitly: you can hand-construct an `AIMessage` yourself and splice it into history "as if it came from the model," to simulate prior conversation turns:

```python
ai_msg = AIMessage("I'd be happy to help you with that question!")

messages = [
    SystemMessage("You are a helpful assistant"),
    HumanMessage("Can you help me?"),
    ai_msg,  # Insert as if it came from the model
    HumanMessage("Great! What's 2+2?")
]

response = model.invoke(messages)
print(response.content)   # "2 + 2 = 4."
```

### Why this matters: the model has no memory of its own

This is the single most important, and most commonly misunderstood, fact in this whole chapter for a backend engineer coming from stateful web sessions: **every call to `model.invoke(...)` is completely stateless.** The model does not remember your last message. There is no session object sitting on OpenAI's or Groq's servers tracking "this is turn 3 of a conversation with user X." Each call starts from zero.

What makes a "conversation" feel continuous is nothing more than **you resending the entire message history, every single time**, as the `messages` list argument. If you want the model to know what was said three turns ago, that turn's `HumanMessage` and `AIMessage` need to physically be present in the list you pass to `.invoke()` on *this* call. Drop a message from the list, and as far as the model is concerned, that exchange never happened.

If you're used to a web framework where a session object silently persists state between requests on the server, this is the opposite: the "state" is the list of messages, and it's your application's job to accumulate, store, and resend it. Section 5 (checkpointers) is exactly LangChain's answer to the bookkeeping problem this creates — but the underlying fact never changes, even with a checkpointer: somewhere, the full history still has to get reassembled and sent to the model on every call. A checkpointer just means *you* don't have to be the one carrying it between HTTP requests.

## 2. Tools: giving the model the ability to DO things, not just talk

Everything so far lets the model talk. Tools are how it starts to act — or rather, how it starts to *ask you* to act on its behalf. Your `3-tools.ipynb` defines a tool this way:

```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location"""
    return f"It's sunny in {location}"

model_with_tools = model.bind_tools([get_weather])
```

Two pieces, matching the notebook's own definition of what a tool is: "A schema, including the name of the tool, a description, and/or argument definitions... A function or coroutine to execute."

### The docstring is not a comment — it's the model's instruction manual

This is the non-obvious point worth dwelling on: `"""Get the weather at a location"""` is not decorative documentation for human readers. The `@tool` decorator reads that docstring and uses it as the tool's **description** in the schema sent to the model. The model never sees your Python function body — it can't read `return f"It's sunny in {location}"`. All it has to decide *whether* and *how* to call `get_weather` is: the tool's name, its argument names and types (from your function signature, `location: str`), and that one docstring sentence.

If the docstring is vague ("`"""Does weather stuff"""`"), the model will guess wrong about when to use it or what arguments to pass. If it's precise, the model calls it correctly far more reliably. Writing a good tool docstring is closer to writing a clear API endpoint description for another engineer than it is to writing an internal code comment — because in a real sense, *the model is the client reading your API docs*, and the docstring is the only documentation it gets.

`model.bind_tools([get_weather])` attaches that schema to the model, producing a new, bound model object (`model_with_tools`) that — on every call — tells the provider's API "here is a function you're allowed to request, and here's its shape."

### What `response.tool_calls` actually contains

```python
response = model_with_tools.invoke("What's the weather like in Boston?")
for tool_call in response.tool_calls:
    print(f"Tool: {tool_call['name']}")
    print(f"Args: {tool_call['args']}")
```

Output from your notebook:

```
Tool: get_weather
Args: {'location': 'Boston'}
```

`response` here is still an `AIMessage`. Its `.tool_calls` attribute is a list of dicts, each with a `name` (which tool the model wants) and `args` (the arguments it decided to pass) — plus an `id` used to match the eventual result back to this specific request.

Here is the point that must be completely unambiguous: **the model never executes the tool itself.** It cannot run your Python function, hit your database, or call a weather API. It only *proposes* a call — a structured request that says "I'd like you to run `get_weather(location='Boston')` and tell me what happens." Nothing happens until *your code* reads `response.tool_calls`, looks up the real function, and invokes it:

```python
# 1. Execute the tool with the arguments the model requested
selected_tool = get_weather  # your tool function
tool_output = selected_tool.invoke(response.tool_calls[0]["args"])
print("Tool Output:", tool_output)   # It's sunny in Boston

# 2. Feed the conversation history + tool result back to the model
messages = [
    ("user", "What's the weather like in Boston?"),
    response,      # The AIMessage containing the tool_call
    tool_output    # The ToolMessage containing the tool's result
]

final_response = model_with_tools.invoke(messages)
print("Final Content:", final_response.content)
```

Notice the shape of `messages` in that second call: the original question, the `AIMessage` that *requested* the tool call, and the tool's actual result — all resent together (this is Section 1's "no memory" rule in action: the model only sees the tool's result because you physically put it back into the message list). Only with all three pieces present can the model produce a final, natural-language answer that incorporates what the tool returned ("Got it—enjoy the sunshine in Boston!").

## 3. The manual tool-execution loop, step by step

Your `3-tools.ipynb` has a markdown cell titled exactly "Tool Execution Loops," and your own `0- PROJECTS\MCP\mcp_client.py` is a complete, working, hand-rolled version of that loop against a real Groq model and real tools (weather, math, a read-only database query). Walking through `run_agent()` line by line is the best way to understand what a "framework agent" is actually doing under the hood, before Section 4 hands that bookkeeping to `create_agent`.

```python
@tool
def weather_tool(city:str)->str:
    """ Get current weather for a given city """
    return get_current_weather(city)

@tool
def math_tool(expression:str) -> str:
    """ Evaluate mathematical expression """
    return evaluate_math_expression(expression)

@tool
def db_tool(query:str)->str:
    """ Execute read only sql queries"""
    return execute_database_query(query)

tools=[weather_tool,math_tool,db_tool]
tools_map={t.name:t for t in tools}

llm=ChatGroq(model="openai/gpt-oss-120b", temperature=0)
llm_with_tools=llm.bind_tools(tools)

def run_agent(user_prompt:str):
    messages=[
        {"role":"system", "content":" you are an agentic assistant with access to weather, math and database tools. Always call relevant tools to answer questions precisely"},
        {"role":"user", "content":user_prompt}
    ]

    # first turn - llm decides whether to call a tool
    ai_message=llm_with_tools.invoke(messages)
    messages.append(ai_message)

    if ai_message.tool_calls:
        for tool_call in ai_message.tool_calls:
            selected_tool=tools_map[tool_call["name"]]
            tool_output=selected_tool.invoke(tool_call["args"])
            messages.append({
                "role":"tool",
                "content": str(tool_output),
                "tool_call_id":tool_call["id"]
            })

        #second turn - model consumes tool outputs and formats final response
        final_response= llm_with_tools.invoke(messages)
        print(f"final agent answer :\n {final_response.content}\n")
    else:
        print(f"direct response:\n {ai_message.content}\n")
```

Breaking that down into the exact steps it performs:

1. **Build the message list.** A `SystemMessage`-equivalent dict establishes the assistant's role ("you have these tools, use them"), followed by the user's actual question.
2. **First `llm_with_tools.invoke()`.** The model reads the prompt and decides: does answering this require a tool, or can I answer directly from what I already know?
3. **Check `ai_message.tool_calls`.** This is the branch point. If the list is empty, the model chose to answer directly — jump straight to printing `ai_message.content`. If it's non-empty, the model wants one or more tools run.
4. **`tools_map={t.name:t for t in tools}` — look up the real function.** The model only gave you a *name string* (`"weather_tool"`); this dict is how your code turns that string back into the actual callable Python object decorated with `@tool`.
5. **Invoke the real tool, for each requested call**, with the exact arguments the model proposed (`tool_call["args"]`), and capture the real return value.
6. **Append a `ToolMessage`-shaped dict with the result**, tagged with `tool_call_id` matching the original request. This ID is what lets the model line up "this result answers *that* specific call" when a response can contain multiple tool calls at once.
7. **Second `llm_with_tools.invoke()`.** Now the message list contains the question, the model's own tool-call request, and the tool's real output — so this second call lets the model read what actually happened and compose a final natural-language answer that uses it.

This is exactly two LLM round-trips wrapping one (or more) ordinary Python function calls in between — and `tools_map` plus the `if ai_message.tool_calls:` check is the entirety of the "intelligence" your code needs to supply. Everything the model does is still just text (or structured JSON) in, text out; the *acting* happens entirely in your Python, between those two `.invoke()` calls.

One limitation worth naming explicitly, because it's visible in `run_agent`'s own structure: this hand-written loop only runs **one round** of tool calls before forcing a final answer. If the second `.invoke()` call decided it needed *yet another* tool call to finish answering, this code has no mechanism to loop again — it would just print whatever `final_response.content` happens to be. That's precisely the gap Section 4 closes.

## 4. `create_agent()` — the framework-provided version of that same loop

Your `3-tools.ipynb` shows the exact same weather example rebuilt with `create_agent`:

```python
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the current weather for a given location/city."""
    return f"The weather in {location} is 72°F and sunny."

model = init_chat_model(model="openai/gpt-oss-120b", model_provider="groq", temperature=0)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant. Use your tools whenever asked about weather."
)

response = agent.invoke({
    "messages": [("user", "What's the weather like in Boston?")]
})

final_message = response["messages"][-1]
print("Final Answer:\n", final_message.content)
```

`create_agent` builds — for you, automatically — exactly the loop you just walked through by hand in Section 3: invoke the model, check for tool calls, look up and run the real tool, append a `ToolMessage`, invoke the model again. The difference, and the entire reason this function exists, is that it **keeps looping**. After each tool-result round, it asks the model again "do you need to call another tool, or are you ready to give a final answer?" — and only stops once the model's response comes back with no further tool calls. This directly removes the limitation called out at the end of Section 3: a `create_agent`-built agent can chain as many sequential tool calls as the task requires, deciding at each step whether it's done, with no fixed round count baked into your code.

Notice the input/output shape is slightly different from the raw `model_with_tools.invoke(messages)` calls in Sections 2 and 3: you invoke the agent with a dict, `{"messages": [...]}`, and it hands back a dict too, with the *full, updated* message list (including every intermediate `AIMessage` tool-call request and every `ToolMessage` result) under `response["messages"]`. The final natural-language answer is simply the last message in that list.

The notebook's `ContactInfo` example (Section 6 below, structured output via `create_agent`'s `response_format=`) shows the same `agent.invoke({"messages": [...]})` shape, which is worth internalizing now: once you're working with `create_agent`, this dict-in/dict-out contract is consistent everywhere, regardless of whether the agent is calling tools, producing structured output, or both.

## 5. Memory and conversation state

Section 1 established the core fact: the model is stateless, and *something* has to resend full history on every call. For a single Python script that's just a variable (`messages = [...]`, appended to in a loop). For a real backend serving many users' conversations at once, that "something" needs to be a proper storage layer — and that's what a **checkpointer** is.

Your `6-middleware.ipynb` introduces it this way:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(model=model, trigger=("messages",10), keep=("messages",4))
    ]
)

config = {"configurable": {"thread_id": "test-1"}}

for q in questions:
    response = agent.invoke({"messages":[HumanMessage(content=q)]}, config)
```

A **checkpointer** is a pluggable storage backend that LangChain (via LangGraph underneath) uses to persist conversation state between calls, keyed by a **thread ID**. `InMemorySaver()` is the simplest possible implementation — it just keeps state in a Python dict in process memory (fine for a notebook or a single-process dev server; a real production service would swap in a database-backed checkpointer instead, same interface). The `config={"configurable":{"thread_id":"test-1"}}` passed into `.invoke()` is what tells the checkpointer *which* conversation this call belongs to.

Why this is worth pausing on: in every one of your `agent.invoke(...)` calls in that loop, you only pass the *new* question — `{"messages":[HumanMessage(content=q)]}` — never the growing history. Yet each subsequent answer in the loop demonstrably has access to everything asked before it (the middleware example in Section 7 depends on exactly this). The checkpointer is doing the resend-the-full-history work from Section 1 on your behalf, server-side, keyed by `thread_id`, instead of you manually accumulating and resending a `messages` list from your own application code.

If you've seen older LangChain material using classes like `ConversationBufferMemory` directly, attached to a chain — know that this is now largely superseded. The current approach, as your own notebook shows, is: pass a `checkpointer` to `create_agent` itself, and pass a `thread_id` through `config` on each `.invoke()` call. The agent and the checkpointer handle the rest.

**Why this matters for a real chat application**, concretely: without a checkpointer, every single HTTP request to your backend would need to carry the *entire* conversation transcript from the client (growing larger, and more expensive to transmit and process, with every turn) just so your server could rebuild the message list before calling the model. With a checkpointer plus a `thread_id`, the server remembers the conversation itself — the client only ever needs to send a `thread_id` (something small, like a session cookie) and the new message. This is the same architectural shift as moving from "client sends its entire state on every request" to "server holds session state, client holds a session key" — a pattern backend engineers already know well from web sessions — just applied to conversation history instead of login state.

## 6. Structured output

Everything so far has produced free text (or a tool-call request). Your `5-structuredoutput.ipynb` addresses a problem flagged back in Chapter 4: free text is unreliable to consume programmatically — you end up writing regexes or hoping the model formats its JSON correctly. `with_structured_output` fixes this by making the model's response *provably* match a schema you define.

The notebook's core example, a Pydantic schema:

```python
from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(description="The title of the movie")
    year: int = Field(description="This year the movie was released")
    director: str = Field(description="The director of the movie")
    rating: float = Field(description="The movies rating out of 10")

model_with_structure = model.with_structured_output(Movie)
response = model_with_structure.invoke("Provide details about the moview Inception")
response
```

Output:

```
Movie(title='Inception', year=2010, director='Christopher Nolan', rating=8.8)
```

That's not a string you have to parse — it's a real, already-validated `Movie` Python object. `.title`, `.year`, `.director`, `.rating` are accessible immediately, each with the type Pydantic enforced (`year` is genuinely an `int`, not a numeral embedded in prose). Under the hood, `with_structured_output` turns your Pydantic class into a tool schema (notice, inspecting `model_with_structure`, it's literally built from the same tool-calling machinery as Section 2 — a `function_calling` tool named `Movie` with `tool_choice` forced to that one function) and parses the model's forced call into your class automatically.

The same `Field(description=...)` pattern from Section 2's tool docstrings applies here too: each field's description is what tells the model what that field means and how to fill it in — the same "the model reads your documentation, not your code" principle.

Your notebook also shows this works identically through `create_agent`, via `response_format=`, with the result landing in `result["structured_response"]`:

```python
class ContactInfo(BaseModel):
    """Contact information for a person."""
    name: str = Field(description="The name of the person")
    email: str = Field(description="The email address of the person")
    phone: str = Field(description="The phone number of the person")

agent = create_agent(model=model, response_format=ContactInfo)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Extract contact info from: John Doe, john@example.com, (555) 123-4567"}]
})
result["structured_response"]
# ContactInfo(name='John Doe', email='john@example.com', phone='(555) 123-4567')
```

Why this matters for building reliable software on top of an LLM, as foreshadowed in Chapter 4: a type-safe, validated Python object can be passed straight into the rest of your application — stored in a database column, matched against a type checker, used in a conditional — with none of the brittleness of regexing free text or hoping the model's ad-hoc JSON always has the same keys. This is the difference between an LLM feature that's a toy and one you can put behind a production API.

## 7. Middleware

Your `6-middleware.ipynb` opens with a clean definition:

> Middleware provides a way to more tightly control what happens inside the agent. Middleware is useful for the following: Tracking agent behavior with logging, analytics, and debugging. Transforming prompts, tool selection, and output formatting. Adding retries, fallbacks, and early termination logic. Applying rate limits, guardrails, and PII detection.

In plain terms: middleware is a hook that runs **before, after, or around** a step of the agent loop from Section 4, letting you intercept or modify what happens without rewriting the loop itself. It's the same cross-cutting-concern idea backend engineers already know from HTTP middleware (auth checks, logging, rate limiting wrapped around a request handler) — just wrapped around agent *steps* instead of HTTP requests.

### `SummarizationMiddleware`: the concrete, worked example

The problem it solves ties straight back to a concept from Chapter 3: context windows are finite, and a long-running conversation — especially one accumulating tool-call results, as your hotel-search example does — will eventually produce more tokens than the model's input window can hold. `SummarizationMiddleware` solves this by watching the conversation's size and, once it crosses a threshold, automatically compressing older messages into a summary while keeping the most recent messages verbatim.

Your notebook's actual hotel-search example:

```python
@tool
def search_hotels(city: str) -> str:
    """Search hotels - returns long response to use more tokens."""
    return f"""Hotels in {city}:
    1. Grand Hotel - 5 star, $350/night, spa, pool, gym
    2. City Inn - 4 star, $180/night, business center
    3. Budget Stay - 3 star, $75/night, free wifi"""

agent = create_agent(
    model=model,
    tools=[search_hotels],
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=model,
            trigger=("tokens", 550),
            keep=("tokens", 200),
        ),
    ]
)

config = {"configurable": {"thread_id": "test-1"}}

cities = ["Paris", "London", "Tokyo", "New York", "Dubai", "Singapore"]
for city in cities:
    response = agent.invoke(
        {"messages": [HumanMessage(content=f"Find hotels in {city}")]},
        config=config
    )
    tokens = count_tokens(response["messages"])
    print(f"{city}: ~{tokens} tokens, {len(response['messages'])} messages")
```

The two parameters are the whole mechanism:

- **`trigger=("tokens", 550)`** — once the accumulated conversation (held by the checkpointer, under `thread_id="test-1"`, across all six `agent.invoke()` calls in that loop) crosses roughly 550 tokens, summarization kicks in.
- **`keep=("tokens", 200)`** — when it does, the *most recent* ~200 tokens' worth of messages are preserved exactly as they were (so the immediate, recent context stays precise), while everything older than that is replaced with a compressed summary generated by the same model.

The same notebook also shows `trigger`/`keep` expressed as a raw message count (`trigger=("messages",10), keep=("messages",4)`) or as a fraction of the model's total context window (`trigger=("fraction",0.005), keep=("fraction",0.002)`) — three different units for the identical idea. As the `cities` loop runs across six sequential hotel searches, each one appends another request/tool-call/tool-result/answer bundle of messages to the same `thread_id`'s history; without this middleware, that history would simply keep growing every turn. With it, older hotel-search turns silently collapse into a summary once the threshold is crossed, so the conversation can continue indefinitely without ever exceeding the model's input limit — while the agent's *recent* reasoning stays untouched and precise.

This is squarely a middleware concern, not something you'd want to hand-code inside your own tool-execution loop from Section 3: it needs to run *around* every agent step, checking size and intervening only when needed, which is exactly the "before/after/around a step" shape middleware exists for.

(Your notebook also demonstrates `HumanInTheLoopMiddleware`, which pauses the agent loop before a sensitive tool call — like `send_email_tool` — executes, and waits for a human `approve`/`edit`/`reject` decision via `Command(resume={...})` before continuing. It's the same middleware concept applied to a different cross-cutting concern: compliance/safety gating instead of context-window management. Worth knowing it exists; the full mechanics are out of scope here.)

## 8. Why an agent loop is fundamentally different from a straight LCEL chain

This is the conceptual payoff of the whole chapter, and it's the direct callback to how Chapter 7 ended.

An LCEL chain — `prompt | model | parser` — has a **fixed, predetermined sequence of steps**, decided entirely by you, the developer, at the time you write the code. No matter what input flows through it, it always executes the same pipeline, in the same order: format the prompt, call the model once, parse the output. The chain has no branching, no looping, no way to decide mid-flight that it needs to do something different. That rigidity is a feature, not a limitation — it's exactly what makes a chain predictable, easy to reason about, and easy to test.

An agent built with `create_agent` has none of that fixed shape. It **decides its own sequence of steps at runtime**, based entirely on what the model chooses to do at each turn: call zero tools and answer directly; call one tool and stop; call three tools in sequence, each informed by the previous one's result, before finally answering; call a tool, get a result, decide it still doesn't have enough information, and call a *different* tool next. None of that branching is written into your Python code the way an `if`/`else` would be — it emerges from the model's own tool-call decisions, turn by turn, and your code (or `create_agent`'s code, doing it for you) just keeps responding to whatever the model asks for until it asks for nothing more.

That's the conceptual leap into genuinely "agentic" behavior: control flow that lives in the model's own reasoning rather than in your source code. It's also exactly why an agent needs the machinery this chapter covered and a chain doesn't — tool-calling to let the model request actions, messages and checkpointers to track what's happened across however many turns it takes, and middleware to keep that unbounded-length process safe and within budget. Chapter 9 picks this up directly: LangGraph is the graph-based execution engine that `create_agent` is quietly built on, and it's what you reach for when you need to design that runtime decision-making explicitly, as a graph of nodes and edges, rather than accepting the default loop `create_agent` gives you. Chapter 15's multi-agent systems take the same idea one level further still — multiple such loops, coordinating with each other.

## Quick recap

- **Messages** (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`) are the fundamental unit of context; each represents a distinct role in the conversation, and `ToolMessage` specifically carries a tool's result back to the model.
- **The model is stateless between calls** — every `.invoke()` must be given the *entire* relevant history; nothing persists on the provider's side automatically.
- **Text prompts vs. message lists** — a bare string is a convenience shortcut for a single `HumanMessage`; use an explicit list the moment you need a system instruction or multi-turn history.
- **`@tool` + docstring** — the decorator turns a function into something the model can request; the docstring is not a comment, it's the description the model actually reads to decide whether/how to call the tool.
- **`model.bind_tools([...])`** — attaches tool schemas to a model so its responses can include `tool_calls`.
- **`response.tool_calls`** — a list of `{name, args, id}` the model *proposed*; the model never executes a tool itself, only requests it — your code is always responsible for running the real function.
- **The manual tool-execution loop** (`mcp_client.py`'s `run_agent`) — invoke, check `tool_calls`, look up and run the real tool via `tools_map`, append a `ToolMessage`, invoke again for the final answer. This is what every framework agent is doing underneath.
- **`create_agent()`** — builds that same loop automatically, and crucially *keeps looping* across multiple rounds of tool calls until the model signals it's done, which a one-shot hand-written loop doesn't do by default.
- **Checkpointer + `thread_id`** — a pluggable, swappable storage layer (e.g. `InMemorySaver()`) that persists conversation state server-side, keyed by a thread ID, so the client only needs to resend a `thread_id` and the new message, not the full history; this supersedes older `ConversationBufferMemory`-style classes.
- **Structured output** (`with_structured_output(Movie)` / `response_format=` on `create_agent`) — turns a free-text-prone response into a validated, type-safe Python object (Pydantic model, `TypedDict`, or dataclass), directly usable by the rest of your application.
- **Middleware** — hooks that run before/after/around agent steps for cross-cutting concerns; `SummarizationMiddleware` is the worked example, auto-compressing older messages once a token/message/fraction trigger is crossed while preserving recent ones verbatim, solving the context-window-overflow problem from Chapter 3 for long-running conversations. (`HumanInTheLoopMiddleware` was noted as the same concept applied to approval gating.)
- **Chains vs. agents** — a chain's step sequence is fixed at write-time by you; an agent's step sequence is decided at run-time by the model's own tool-call choices. That shift — control flow living in the model's reasoning instead of your source code — is what "agentic" actually means, and it's the foundation Chapter 9 (LangGraph) and Chapter 15 (multi-agent systems) build on.
