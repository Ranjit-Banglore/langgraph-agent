from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()

# tool1 do the web search
web_search = TavilySearch(max_results=1, topic="general")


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


if __name__ == "__main__":
    history = []
    print("Agent ready. Type 'exit' to quite\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ("exit", "quite"):
            break
        history.append({"role": "user", "content": user_input})
        result = app.invoke({"messages": history})
        reply = result["messages"][-1]
        history.append({"role": "assistant", "content": reply.content})
        print("Agent:", reply.content, "\n")
