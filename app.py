import asyncio

from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()

# tool1 do the web search
web_search = TavilySearch(max_results=5, topic="general")


@tool
def calculator(expression: str) -> str:
    """Evaluate basic math expression"""
    return str(eval(expression))


tools = [web_search, calculator]

model = ChatOpenAI(model="gpt-4o-mini")

model_wth_tools = model.bind_tools(tools)

SYSTEM_PROMPT = """
    You are a helpful real-time assistant. Use web_search for anything,
    current or factual. Use other tools when relevant.
"""


# node 1
def call_model(state: MessagesState):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
    response = model_wth_tools.invoke(messages)
    return {"messages": [response]}


# node 2
tool_node = ToolNode(tools)


# build graph
graph = StateGraph(MessagesState)
graph.add_node("agent", call_model)
graph.add_node("tools", tool_node)


graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # -> tools or END

graph.add_edge("tools", "agent")  # loop back after a tool run.

app = graph.compile()


# --chat loop ----


async def chat():
    history = []
    print("Agent ready. Type 'exit' to quit\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user_input})

        print("Agent: ", end="", flush=True)
        full_response = ""
        async for event in app.astream_events(
            {"messages": history}, version="v2"
        ):
            if (
                event["event"] == "on_chat_model_stream"
                and event["metadata"].get("langgraph_node") == "agent"
            ):
                chunk = event["data"]["chunk"]
                if chunk.content:
                    print(chunk.content, end="", flush=True)
                    full_response += chunk.content

        print("\n")
        history.append({"role": "assistant", "content": full_response})


if __name__ == "__main__":
    asyncio.run(chat())
