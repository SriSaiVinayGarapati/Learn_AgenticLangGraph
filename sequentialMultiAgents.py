import os
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from IPython.display import Image, display

load_dotenv()

llm = init_chat_model("groq:openai/gpt-oss-120b" , max_retries=5)


# ===================================
# State Definition
# ===================================

class AgentState(MessagesState):
    next_agent: str


# ===================================
# Define Tools
# ===================================

@tool
def search_web(query: str) -> str:
    """Search the web for information."""

    search = TavilySearchResults(max_results=3)
    results = search.invoke(query)

    return str(results)


@tool
def write_summary(content: str) -> str:
    """Prepare research findings for report generation."""

    return f"Research findings:\n\n{content}"


# Shared ToolNode

tools = [search_web, write_summary]

tool_node = ToolNode(tools)


# ===================================
# Researcher Agent
# ===================================

def researcher_agent(state: AgentState):

    messages = state["messages"]

    system_msg = SystemMessage(
        content="""You are a research assistant.
        Use the search_web tool to find information about
        the user's request. Once you receive the search
        results, present your research findings."""
    )

    researcher_llm = llm.bind_tools([search_web])

    response = researcher_llm.invoke(
        [system_msg] + messages
    )

    return {
        "messages": [response],
        "next_agent": "researcher"
    }


# ===================================
# Writer Agent
# ===================================

def writer_agent(state: AgentState):

    last_message = state["messages"][-1]

    if isinstance(last_message, ToolMessage) and last_message.name == "write_summary":

        system_msg = SystemMessage(
            content="""You are a technical writer.
            Generate a 300-word report using only
            the provided content."""
        )

        response = llm.invoke([
            system_msg,
            HumanMessage(content=last_message.content)
        ])

    else:

        system_msg = SystemMessage(
            content="""You are a technical writer.
            Use the write_summary tool to process
            the provided research findings."""
        )

        writer_llm = llm.bind_tools([write_summary])

        response = writer_llm.invoke([
            system_msg,
            HumanMessage(content=last_message.content)
        ])

    return {
        "messages": [response],
        "next_agent": "writer"
    }


# ===================================
# Router After Tool Execution
# ===================================

def route_after_tools(state: AgentState):

    return state["next_agent"]


# ===================================
# Build Graph
# ===================================

workflow = StateGraph(AgentState)

# Add Nodes

workflow.add_node("researcher", researcher_agent)
workflow.add_node("writer", writer_agent)
workflow.add_node("tools", tool_node)


# ===================================
# Define Edges
# ===================================

workflow.add_edge(START, "researcher")


# Researcher Conditional Routing

workflow.add_conditional_edges(
    "researcher",
    tools_condition,
    {
        "tools": "tools",
        END: "writer"
    }
)


# Writer Conditional Routing

workflow.add_conditional_edges(
    "writer",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)


# Routing After Tool Execution

workflow.add_conditional_edges(
    "tools",
    route_after_tools,
    {
        "researcher": "researcher",
        "writer": "writer"
    }
)


# ===================================
# Compile Graph
# ===================================

final_workflow = workflow.compile()


# ===================================
# Visualize Graph
# ===================================

final_workflow.get_graph().print_ascii()


# ===================================
# Invoke Graph
# ===================================

response = final_workflow.invoke({
    "messages": "Research about the use cases of Agentic AI in business"
})


# Print All Messages

# for message in response["messages"]:
#     message.pretty_print()


# Print Final Response

print(response["messages"][-1].content)