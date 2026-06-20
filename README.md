# LangGraph ReAct Agent

A conversational AI agent built with [LangGraph](https://langchain-ai.github.io/langgraph/) that uses the **ReAct** (Reasoning + Acting) pattern to answer questions by dynamically choosing between web search and a calculator — with real-time token streaming in the terminal.

```
You: What's the mass of the sun in kg, and what's that divided by Earth's mass?

Agent: The Sun's mass is approximately 1.989 × 10³⁰ kg. Let me calculate
the ratio…  The Sun is about 332,946 times more massive than Earth.
```

---

## Architecture

The agent is a two-node **state graph** that loops until the LLM decides no more tools are needed:

```
                ┌──────────────┐
                │    START     │
                └──────┬───────┘
                       │
                       ▼
               ┌───────────────┐
          ┌───▶│    Agent      │───── no tool call ────▶ END
          │    │  (GPT-4o-mini)│
          │    └───────┬───────┘
          │            │
          │       tool call
          │            │
          │            ▼
          │    ┌───────────────┐
          │    │    Tools      │
          │    │ ┌───────────┐ │
          └────│ │web_search │ │
               │ │calculator │ │
               │ └───────────┘ │
               └───────────────┘
```

| Node | Role |
|------|------|
| **Agent** | Receives the conversation history (with a system prompt), invokes the LLM, and returns either a final answer or a tool-call request. |
| **Tools** | Executes whichever tool the LLM selected and feeds the result back to the Agent node. |

The conditional edge after `Agent` is the key: LangGraph's built-in `tools_condition` inspects the latest AI message — if it contains a tool call, the graph routes to `Tools`; otherwise it routes to `END`.

### Tools

| Tool | Source | Description |
|------|--------|-------------|
| **web_search** | `langchain-tavily` (`TavilySearch`) | Real-time web search via the [Tavily API](https://tavily.com/). Returns up to 5 results per query. |
| **calculator** | Custom `@tool` function | Evaluates basic arithmetic expressions. |

---

## Quick Start

### Prerequisites

- Python 3.11+
- API keys for **OpenAI** and **Tavily**

### 1. Clone & enter the repo

```bash
git clone <repo-url>
cd langgraph-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

### 5. Run the agent

```bash
python app.py
```

You'll see the prompt:

```
Agent ready. Type 'exit' to quit

You: _
```

Type a question and watch the response stream in token-by-token. Type `exit` or `quit` to end the session.

---

## Project Structure

```
langgraph-agent/
├── app.py               # Entire agent: graph definition, tools, chat loop
├── requirements.txt     # Python dependencies
├── .env                 # API keys (git-ignored)
├── .gitignore
└── README.md
```

---

## How Streaming Works

The chat loop uses LangGraph's `astream_events` (v2) to receive server-sent events as the LLM generates tokens:

```python
async for event in app.astream_events({"messages": history}, version="v2"):
    if (
        event["event"] == "on_chat_model_stream"
        and event["metadata"].get("langgraph_node") == "agent"
    ):
        chunk = event["data"]["chunk"]
        if chunk.content:
            print(chunk.content, end="", flush=True)
```

Only tokens from the **agent node** are printed — tool-call JSON and tool-result messages are silently consumed, so the user sees only the final natural-language answer streamed in real time.

---

## Configuration

| Parameter | Location | Default | Notes |
|-----------|----------|---------|-------|
| LLM model | `app.py` → `ChatOpenAI(model=...)` | `gpt-4o-mini` | Swap to `gpt-4o`, `gpt-4-turbo`, etc. |
| Search results | `app.py` → `TavilySearch(max_results=...)` | `5` | Fewer results = faster + cheaper |
| Search topic | `app.py` → `TavilySearch(topic=...)` | `"general"` | Use `"news"` for recent events |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `langgraph` | State-graph orchestration and ReAct loop |
| `langchain` | Base abstractions (`@tool`, message types) |
| `langchain-openai` | OpenAI chat model integration |
| `langchain-tavily` | Tavily web-search tool |
| `python-dotenv` | Load `.env` variables at startup |

---

## Example Session

```
Agent ready. Type 'exit' to quit

You: Who won the 2024 Champions League final?
Agent: Real Madrid won the 2024 UEFA Champions League final, defeating
Borussia Dortmund 2-0 at Wembley Stadium on June 1, 2024.

You: What's 1453 * 27 + 99?
Agent: 1453 × 27 + 99 = 39,330.

You: exit
```

---

## License

This project is provided as-is for educational and experimental purposes.
