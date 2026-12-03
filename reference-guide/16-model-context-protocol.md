# Model Context Protocol (MCP) Deep Dive

## Where this fits in your GenAI journey

Chapter 8 taught you LangChain's own tool-calling loop — `@tool`, `bind_tools`, and a manual while-loop that feeds tool results back to the model. Your `0- PROJECTS\MCP\mcp_client.py` is built on exactly that pattern, and it works, as `response.txt` proves. But here's the gap worth naming plainly, once: that file imports `get_current_weather`, `evaluate_math_expression`, and `execute_database_query` directly from `mcp_server.py` and calls them in the same process — it never actually speaks the Model Context Protocol. It's a perfectly reasonable starting point with well-documented, well-typed tools, but it skips the one thing MCP exists to provide: a real protocol boundary between a client and a server running as separate processes, with the client *discovering* tools at runtime instead of importing them by name. This chapter keeps your exact three tools and your exact agent loop, and rebuilds only the plumbing between them so it matches both the real MCP spec and what your resume bullet already claims.

## 1. The problem MCP solves

Before MCP, if you wanted an AI application to use an external tool — a weather API, a database, a search engine — you wrote custom glue code for that specific tool, inside that specific application. Build a second AI application that needs the same weather data, and you write the glue code again, from scratch, because the first app's integration was never meant to be reused anywhere else. Scale that up: N different AI applications, each needing access to M different tools, and you end up writing roughly N × M custom integrations — every pair gets its own bespoke wiring, none of it portable.

MCP (Model Context Protocol), introduced by Anthropic in late 2024, solves this by standardizing the *interface* between AI applications and the tools/data sources they use, rather than standardizing any one tool. Anthropic's own analogy is the clearest way to hold this in your head: think of **USB-C**. Before USB-C, every peripheral — printer, external drive, camera — needed its own proprietary port and cable. USB standardized the physical connector *and* the communication protocol, so any USB-compliant device works with any USB-compliant port, no custom cable required. MCP is that same idea applied to AI tool integration: any MCP-compliant **client** can talk to any MCP-compliant **server**, with zero custom glue code, because both sides agree on the same message format and the same rules for discovery and invocation. Write a server once, and every MCP-aware application — Claude Desktop, an IDE assistant, your own agent — can use it immediately.

## 2. The three architectural roles: Host, Client, Server

MCP defines three distinct roles, and it's worth being precise about each because the terms get used loosely elsewhere:

- **Host** — the end-user-facing AI application itself. This is the thing a person actually interacts with: Claude Desktop, an AI-powered IDE, or — in your case — your own custom Python agent script. The host owns the overall conversation and decides when to reach for a tool.
- **Client** — a component *inside* the host that manages one single, 1:1 connection to one specific MCP server. The client is the part that actually speaks the protocol: it opens the connection, sends the discovery and invocation requests, and hands results back to the host. "Client" and "host" are easy to blur together because in a small project they're often the same script, but conceptually the host is the application, and the client is the connection-management piece living inside it.
- **Server** — a separate process or program that exposes tools, resources, and/or prompts according to the MCP spec. The server has no idea what application is calling it, and doesn't need to — it just answers protocol-correct requests.

The reason this three-way split matters in practice: a single host is not limited to one client/server pair. A host can run **multiple clients simultaneously**, each one connected to a *different* server — one client talking to your weather server, another to a filesystem server, another to a company-internal database server. The host aggregates tools from all of them into one unified toolset the underlying LLM can choose from. That's the real payoff: one AI application, many independent tool providers, no provider needing to know about any other, or about the application itself beyond the protocol.

## 3. The three things an MCP server can expose: Tools, Resources, Prompts

The MCP spec defines three distinct kinds of things a server can offer a client. They get conflated a lot in casual explanations, so here's the precise distinction:

- **Tools** — functions the AI model can actively *call* to take an action or fetch dynamic data, with arguments the model fills in. This is the category almost all real-world MCP usage lives in, including yours. Your three functions map onto it directly: `get_current_weather(city)` calls the wttr.in API and returns current conditions; `evaluate_math_expression(expression)` safely parses and evaluates an arithmetic expression using Python's `ast` module (so it never runs arbitrary code, unlike a raw `eval()`); `execute_database_query(query)` simulates running a read query against a database and returning rows. Each of these is exactly what MCP means by a "tool": a named, callable, argument-taking action.
- **Resources** — read-only data the host can fetch and drop into the model's context, without the model "calling" anything in the active, decision-making sense a tool call implies. Think of a resource as something closer to what you built in Chapter 12's RAG pipeline: a file's contents, a database schema, a document — context to be retrieved and stuffed into a prompt. The difference from a tool is passivity: a resource is pulled in as background information, not invoked as an action with side effects.
- **Prompts** — reusable prompt *templates* that a server can ship alongside its tools. If you're the author of a tool server, you're also in the best position to know the prompt patterns that get your own tools used correctly and efficiently — MCP lets you package those patterns and hand them to any client that connects, instead of every downstream developer re-inventing the right way to ask for your tool.

For a project like yours — weather, math, a database query — you will spend essentially all of your time in **Tools**. Resources and Prompts exist, and you should recognize the terms, but they're not where the bulk of real MCP servers (yours included) do their work.

## 4. Transports: stdio vs. Streamable HTTP/SSE

The client and server are separate processes by design — that separation is the whole point — so they need an agreed-upon way to actually exchange bytes. MCP currently standardizes two transports:

- **stdio (standard input/output)** — the client launches the server as a local child process and the two communicate by writing to and reading from that process's standard input and output streams. No network socket, no port to open, no authentication layer — it's the simplest transport, and it only works when the client and server run on the *same machine*. This is the natural fit for a local tool server like yours: your weather/math/database server has no reason to run anywhere other than right next to the client that uses it, so stdio is exactly the transport you want.
- **Streamable HTTP (with Server-Sent Events)** — the server runs as its own independent, long-lived process, potentially on a completely different machine, and the client connects to it over HTTP, with the server able to stream multiple events back over a single request using SSE. This is what you reach for the moment a server needs to be shared — multiple clients hitting the same server, a server exposed to the internet, a server you don't control the lifecycle of. (Earlier MCP versions used a plain HTTP+SSE transport; Streamable HTTP is the current, consolidated version of that remote transport.)

For your project specifically: stdio is the right and sufficient choice. There's no requirement to expose your weather/math/db server to any machine other than the one running your agent.

## 5. JSON-RPC under the hood, briefly

Whichever transport carries the bytes, the messages themselves are formatted as **JSON-RPC 2.0** — a long-established, minimal standard for request/response messaging. You don't need a deep JSON-RPC tutorial to work with MCP productively, just enough to recognize it when you see it in a debug log: a request is a JSON object with a `method` name (e.g., `tools/list` or `tools/call`), a `params` object carrying whatever arguments that method needs, and an `id` that the response echoes back so the caller can match a given response to the request that triggered it (since requests and responses can arrive out of order, especially over HTTP). A response carries either a `result` or an `error`, tagged with that same `id`. That's the entire shape. MCP builds its tool discovery and tool invocation semantics as a defined set of JSON-RPC methods on top of this.

## 6. Building a real MCP server with the official SDK

Your current `mcp_server.py` imports `MCPServer` from `mcp.server.mcpserver`. That class name doesn't exist in the official `mcp` Python SDK — the real SDK's high-level server class is `FastMCP`, imported from `mcp.server.fastmcp`. The good news: your instinct to decorate each function with `@mcp.tool()` was exactly right — that part carries over unchanged. Here is the same server, same three tools, rewritten against the real SDK:

```python
# mcp_server.py  — a real MCP server using the official SDK
from mcp.server.fastmcp import FastMCP
import requests
import ast
import operator

mcp = FastMCP("EnterpriseToolServer")

# Tool 1: Live weather API
@mcp.tool()
def get_current_weather(city: str) -> str:
    """Fetches current temperature and weather conditions for a given city."""
    url = f"https://wttr.in/{city}?format=j1"
    try:
        res = requests.get(url, timeout=5).json()
        current = res["current_condition"][0]
        temp = current["temp_C"]
        desc = current["weatherDesc"][0]["value"]
        return f"Weather in {city}: {temp} celsius, {desc}"
    except Exception as e:
        return f"Could not retrieve weather for {city}: {str(e)}"

# Tool 2: Safe, AST-based math evaluator
@mcp.tool()
def evaluate_math_expression(expression: str) -> str:
    """Evaluates a mathematical expression using a restricted AST parser (no eval())."""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }

    def eval_node(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return allowed_operators[type(node.op)](eval_node(node.left), eval_node(node.right))
        raise ValueError("Unsupported operation")

    try:
        tree = ast.parse(expression, mode="eval")
        result = eval_node(tree.body)
        return f"Result: {result}"
    except Exception as e:
        return f"Math evaluation error: {str(e)}"

# Tool 3: Mock database query execution
@mcp.tool()
def execute_database_query(query: str) -> str:
    """Simulates executing a read-only SQL query against a mock database."""
    mock_db = {
        "select count(*) from candidate_assessments": "Total records: 1420 candidates",
        "select status from risk_controls where id = 'rc-101'": "Status: Compliant (audited Q3 2026)",
    }
    return mock_db.get(query.strip().lower(), "Query executed successfully. 0 rows returned")

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

The two changes that matter are `from mcp.server.fastmcp import FastMCP` / `mcp = FastMCP("EnterpriseToolServer")` in place of the nonexistent `MCPServer`, and `mcp.run(transport="stdio")` at the bottom, which makes the transport choice explicit (Section 4). Everything else — the decorator, the function bodies, the docstrings — is your own code, unchanged.

## 7. Building a real MCP client: dynamic discovery instead of hardcoded imports

This is where the real protocol boundary shows up. Your current client's import line —

```python
from mcp_server import get_current_weather, evaluate_math_expression, execute_database_query
```

— only works because the client happens to know, at the time you wrote it, exactly which three functions exist in `mcp_server.py`. That's the opposite of what MCP is for. A real MCP client spawns the server as a *subprocess*, opens a session over stdio, and asks the server what tools it has — it never imports server internals:

```python
# mcp_client_discovery.py — a real MCP client over stdio
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(
    command="python",
    args=["mcp_server.py"],   # the server, launched as a separate process
)

async def main():
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Dynamic discovery — the client has NOT imported anything from
            # mcp_server.py. It asks the server what it can do, at runtime.
            tools_response = await session.list_tools()
            for t in tools_response.tools:
                print(f"Discovered tool: {t.name} — {t.description}")

            # Invoke a discovered tool by name, over the protocol
            result = await session.call_tool(
                "get_current_weather", arguments={"city": "Bangalore"}
            )
            print(result.content)

asyncio.run(main())
```

Compare the two side by side: your current code reads `from mcp_server import get_current_weather` — a compile-time, source-level dependency on the server's exact internals. The real client reads `session.list_tools()` — a runtime, protocol-level question ("what can you do?") that works identically no matter what server answers it, as long as that server speaks MCP. That's the entire upgrade this chapter is making: the mechanism by which the client learns about tools moves from "I read your source code" to "I asked you, over the protocol, and you told me." Everything downstream — binding tools to an LLM, running the tool-calling loop — is unaffected by this change, which is exactly why it's worth making.

## 8. Bridging real MCP tools into your LangChain agent

Once `session.list_tools()` gives you a dynamically-discovered list, you need each one wrapped as a LangChain-compatible `@tool` function so `bind_tools` and your existing tool-calling loop (Chapter 8, and your own `run_agent` function) can use it unmodified. The wrapping is mechanical: for each discovered tool, create a LangChain tool whose body calls `session.call_tool(name, arguments)` against the live MCP session, rather than calling a Python function directly:

```python
from langchain_core.tools import tool

def make_langchain_tool(session, mcp_tool):
    @tool(mcp_tool.name, description=mcp_tool.description)
    async def _wrapped(**kwargs):
        result = await session.call_tool(mcp_tool.name, arguments=kwargs)
        return result.content
    return _wrapped

langchain_tools = [make_langchain_tool(session, t) for t in tools_response.tools]
llm_with_tools = llm.bind_tools(langchain_tools)
```

Everything past this line — `llm_with_tools.invoke(messages)`, checking `ai_message.tool_calls`, appending `ToolMessage`s, looping until the model stops calling tools — is your existing `run_agent` function from `mcp_client.py`, untouched. The only thing that changed is *where the tool list came from*: dynamically discovered over an MCP session instead of hardcoded as direct imports. If you'd rather not hand-write this wrapping loop yourself, the community-maintained `langchain-mcp-adapters` package does exactly this conversion for you — point it at an MCP session and it returns a ready-to-bind list of LangChain tools. Either way, the principle is the same: MCP changes your tool *sourcing*, not your agent *architecture*.

## 9. "Robust JSON schema contracts," explained concretely

Your resume bullet's phrase "robust JSON schema contracts" has a precise, literal meaning in MCP, not a marketing one. When a server declares a tool with `@mcp.tool()`, the SDK inspects that function's **type hints** and **docstring** and automatically generates a JSON Schema describing the tool: its name, its human-readable description, and the exact shape of the arguments it expects (names, types, which are required). This schema is what travels over the protocol in response to `list_tools()` — it's literally how a client (and, through the client, the underlying LLM) learns how to call a tool it has never seen the source code of.

This is precisely why the careful type hints and docstrings your `mcp_server.py` already writes — `city: str`, `"""Fetches current temperature and weather conditions for given city"""` — aren't just good Python hygiene. They are, verbatim, the material the JSON schema contract is built from. A vague docstring or a missing type hint doesn't just make the code less readable to a human; it degrades the actual contract the model relies on to call your tool correctly. "Robust" here means: type hints that are accurate and specific, and docstrings that describe exactly what the tool does and what each argument means — because that's the entirety of what the model gets to go on.

## 10. "Automated fallbacks," explained concretely

The other resume phrase, "automated fallbacks," maps onto a short, specific list of failure modes that a production-grade MCP client has to anticipate, since none of them are hypothetical for your own three tools:

- **A tool call itself fails** — the wttr.in request times out, or the mock database "connection" would be unreachable in a real system. Your existing `get_current_weather` already does this correctly: it wraps the request in `try/except` and returns a readable error string (`"Could not retrieve weather for {city}: ..."`) rather than letting an exception propagate. That returned string becomes the content of a `ToolMessage`, so the LLM sees the failure as data and can respond sensibly ("I couldn't reach the weather service for that city") instead of the whole agent crashing.
- **The server itself is unavailable** — connection refused, the subprocess never started, or it crashed mid-session. A robust client wraps `session.call_tool(...)` (and the initial connection) in its own error handling at the client level, so a dead server produces a clear error the host can act on, not an unhandled exception that takes down the agent loop.
- **A tool returns a well-formed error rather than throwing** — some tools signal failure through their return value (e.g., "0 rows returned" when a query is malformed) rather than an exception. The calling code needs to treat that as a signal worth surfacing, not silently swallow it.

"Automated" fallback, concretely, means the client has pre-wired logic for each of these cases — timeouts, retries where appropriate, and a graceful error message fed back to the LLM — so a single tool's bad day degrades that one answer rather than the whole agent. If you have more than one server configured for an overlapping capability (say, two different weather providers), an automated fallback can also mean retrying the same request against the second server when the first one fails. This is the same resilience vocabulary you already use for any backend service — timeouts, retries, graceful degradation — applied specifically to the tool-calling layer of an agent.

## 11. MCP vs. plain LangChain tool-calling — when to actually use MCP

Be honest with yourself about this trade-off, because MCP is not free:

- **Use plain LangChain `@tool` functions (Chapter 8)** when you're building one application, with tools that will only ever be called by that one application, and you have no intention of anyone else reusing them. This is simpler: no subprocess to manage, no protocol handshake, no transport decision, no separate server process to keep alive. Your original `mcp_client.py`, judged purely as "an agent with three tools," is a completely reasonable LangChain project on its own terms.
- **Reach for MCP** specifically when you want your tools to be **reusable and discoverable** across more than one AI application — the same weather/math/db server usable by your custom agent *and* by Claude Desktop *and* by a teammate's unrelated project, with zero of them needing custom integration code. It's equally valuable in the other direction: when you want to **consume** tools someone else built — a community or third-party MCP server for, say, GitHub, Slack, or a specific SaaS product — without writing bespoke integration code for each one. The overhead (a separate process, a protocol layer, the discovery round-trip) buys you that reusability. If you don't need the reusability, you're paying overhead for nothing — which is exactly why it's worth being deliberate about which situation you're actually in before reaching for MCP by default.

## Quick recap

- **The N×M integration problem** — without a standard, every AI app needs custom glue for every tool; MCP is the USB-C-style universal connector that removes it.
- **Host** — the user-facing AI application (Claude Desktop, your own agent script).
- **Client** — the component inside the host managing one 1:1 connection to one server; a host can run many clients, each wired to a different server.
- **Server** — a separate process exposing tools/resources/prompts per the MCP spec; it knows nothing about who's calling it.
- **Tools** — callable actions the model can invoke (your weather/math/db functions); where almost all real MCP usage lives.
- **Resources** — read-only context data a host can pull in, conceptually like what you'd retrieve for a RAG prompt (Chapter 12).
- **Prompts** — reusable prompt templates a server can ship alongside its own tools.
- **stdio transport** — client spawns server as a local child process, talks over stdin/stdout; the right choice for your single-machine weather/math/db server.
- **Streamable HTTP (SSE)** — client and server talk over HTTP, server can run remotely and serve multiple clients; needed once a server must be shared.
- **JSON-RPC 2.0** — the message format underneath both transports: a `method`, `params`, and an `id` that pairs each response to its request.
- **`FastMCP`** — the real official SDK's server class (`mcp.server.fastmcp`), not `MCPServer` from `mcp.server.mcpserver`; `@mcp.tool()` and `mcp.run(transport="stdio")` are the correct, real calls.
- **`StdioServerParameters` + `stdio_client` + `ClientSession`** — the real client-side building blocks that spawn the server subprocess and open a protocol session.
- **`session.list_tools()`** — dynamic, runtime tool discovery; the direct fix for the hardcoded `from mcp_server import ...` import in the current client.
- **`session.call_tool(name, arguments)`** — invoking a discovered tool over the protocol, in place of calling the Python function directly.
- **Bridging to LangChain** — wrap each discovered MCP tool in a LangChain `@tool` that calls `session.call_tool` internally, so `bind_tools` and your existing agent loop need no other changes; `langchain-mcp-adapters` automates this wrapping.
- **JSON schema contracts** — auto-generated from a tool's type hints and docstring; the literal mechanism letting a client (and the LLM) call a tool correctly without reading its source.
- **Automated fallbacks** — graceful handling of a failed tool call, an unreachable server, or an error-returning tool, so one tool's failure degrades gracefully instead of crashing the agent — ordinary backend resilience applied to the tool-calling layer.
- **MCP vs. plain LangChain tools** — use plain `@tool` for a single, closed application; use MCP when tools need to be reusable/discoverable across multiple clients, or when consuming someone else's server.
