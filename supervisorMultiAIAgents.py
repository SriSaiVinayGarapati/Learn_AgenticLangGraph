from dotenv import load_dotenv
from typing import Dict, Literal
from datetime import datetime

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END, MessagesState

from IPython.display import Image, display

load_dotenv()

llm = init_chat_model("groq:openai/gpt-oss-120b")


# ===================================
# State Definition
# ===================================

class SupervisorState(MessagesState):

    next_agent: str
    research_data: str
    analysis: str
    final_report: str
    task_complete: bool
    current_task: str


# ===================================
# Create Supervisor Chain
# ===================================

def create_supervisor_chain():

    supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are a supervisor managing a team of agents:

        1. Researcher - Gathers information and data
        2. Analyst - Analyzes data and provides insights
        3. Writer - Creates reports and summaries

        Based on the current state, decide which agent
        should work next.

        Current state:
        - Has research data: {has_research}
        - Has analysis: {has_analysis}
        - Has report: {has_report}

        Follow these instructions:

        - If research is missing, select researcher.
        - If research is available but analysis is missing,
          select analyst.
        - If research and analysis are available but the
          report is missing, select writer.
        - If the report is available, respond with DONE.

        Respond with ONLY the agent name
        (researcher/analyst/writer) or DONE.
        """),

        ("human", "{task}")
    ])

    return supervisor_prompt | llm


# ===================================
# Supervisor Agent
# ===================================

def supervisor_agent(state: SupervisorState) -> Dict:

    messages = state["messages"]

    # Preserve the original user task
    task = state.get("current_task") or (
        messages[0].content if messages else "No task"
    )

    # Check what has been completed
    has_research = bool(state.get("research_data", ""))
    has_analysis = bool(state.get("analysis", ""))
    has_report = bool(state.get("final_report", ""))

    # Get LLM decision
    chain = create_supervisor_chain()

    decision = chain.invoke({
        "task": task,
        "has_research": has_research,
        "has_analysis": has_analysis,
        "has_report": has_report
    })

    # Extract decision
    decision_text = decision.content.strip().lower()

    print("Supervisor Decision:", decision_text)

    # Validate the decision against the current state
    if has_report:

        next_agent = "end"

        supervisor_msg = (
            "Supervisor: All tasks are complete."
        )

    elif decision_text == "researcher" and not has_research:

        next_agent = "researcher"

        supervisor_msg = (
            "Supervisor: Assigning task to Researcher."
        )

    elif (
        decision_text == "analyst"
        and has_research
        and not has_analysis
    ):

        next_agent = "analyst"

        supervisor_msg = (
            "Supervisor: Research completed. "
            "Assigning task to Analyst."
        )

    elif (
        decision_text == "writer"
        and has_research
        and has_analysis
        and not has_report
    ):

        next_agent = "writer"

        supervisor_msg = (
            "Supervisor: Analysis completed. "
            "Assigning task to Writer."
        )

    # Fallback if the LLM makes an incorrect decision
    elif not has_research:

        next_agent = "researcher"

        supervisor_msg = (
            "Supervisor: Research is required."
        )

    elif not has_analysis:

        next_agent = "analyst"

        supervisor_msg = (
            "Supervisor: Analysis is required."
        )

    else:

        next_agent = "writer"

        supervisor_msg = (
            "Supervisor: Final report is required."
        )

    return {
        "messages": [AIMessage(content=supervisor_msg)],
        "next_agent": next_agent,
        "current_task": task
    }


# ===================================
# Agent 1: Researcher
# ===================================

def researcher_agent(state: SupervisorState) -> Dict:

    task = state["current_task"]

    research_prompt = f"""
    As a research specialist, provide comprehensive
    information about the following task:

    Task:
    {task}

    Include:
    1. Key facts and background
    2. Important developments
    3. Relevant statistics, where reliable
    4. Notable examples or case studies

    Be concise but thorough.
    Do not invent statistics or unsupported facts.
    """

    # Invoke LLM
    research_response = llm.invoke([
        HumanMessage(content=research_prompt)
    ])

    research_data = research_response.content

    # Create agent completion message
    agent_message = (
        f"Researcher: I've completed the research on '{task}'."
    )

    return {
        "messages": [AIMessage(content=agent_message)],
        "research_data": research_data,
        "next_agent": "supervisor"
    }


# ===================================
# Agent 2: Analyst
# ===================================

def analyst_agent(state: SupervisorState) -> Dict:

    research_data = state["research_data"]

    task = state["current_task"]

    analysis_prompt = f"""
    As a data analyst, analyze the following research
    data and provide meaningful insights.

    Task:
    {task}

    Research Data:
    {research_data}

    Provide:
    1. Key insights and patterns
    2. Strategic implications
    3. Risks and opportunities
    4. Recommendations

    Focus on actionable insights related to the task.
    Do not introduce unsupported facts.
    """

    # Invoke LLM
    analysis_response = llm.invoke([
        HumanMessage(content=analysis_prompt)
    ])

    analysis = analysis_response.content

    # Create agent completion message
    agent_message = "Analyst: I've completed the analysis."

    return {
        "messages": [AIMessage(content=agent_message)],
        "analysis": analysis,
        "next_agent": "supervisor"
    }


# ===================================
# Agent 3: Writer
# ===================================

def writer_agent(state: SupervisorState) -> Dict:

    research_data = state["research_data"]

    analysis = state["analysis"]

    task = state["current_task"]

    writing_prompt = f"""
    As a professional technical writer, create an
    executive report based on the following information.

    Task:
    {task}

    Research Findings:
    {research_data}

    Analysis:
    {analysis}

    Create a well-structured report with:

    1. Executive Summary
    2. Key Findings
    3. Analysis and Insights
    4. Recommendations
    5. Conclusion

    Keep it professional and concise.
    Do not introduce unsupported facts.
    """

    # Invoke LLM
    report_response = llm.invoke([
        HumanMessage(content=writing_prompt)
    ])

    report = report_response.content

    # Format the final report
    final_report = f"""
FINAL REPORT
{'=' * 50}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Topic: {task}
{'=' * 50}

{report}

{'=' * 50}
Report compiled by Multi-Agent AI System powered by Groq
"""

    return {
        "messages": [
            AIMessage(content="Writer: Final report completed.")
        ],
        "final_report": final_report,
        "next_agent": "supervisor",
        "task_complete": True
    }


# ===================================
# Router Function
# ===================================

def router(state: SupervisorState) -> Literal[
    "supervisor",
    "researcher",
    "analyst",
    "writer",
    "__end__"
]:

    next_agent = state.get("next_agent", "supervisor")

    # End execution if task is completed
    if next_agent == "end" or state.get("task_complete", False):

        return END

    # Route to the respective agent
    if next_agent in [
        "supervisor",
        "researcher",
        "analyst",
        "writer"
    ]:

        return next_agent

    # Default routing
    return "supervisor"


# ===================================
# Build Graph
# ===================================

workflow = StateGraph(SupervisorState)

# Add Nodes
workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("writer", writer_agent)


# ===================================
# Define Entry Point
# ===================================

workflow.add_edge(START, "supervisor")


# ===================================
# Conditional Routing
# ===================================

for node in [
    "supervisor",
    "researcher",
    "analyst",
    "writer"
]:

    workflow.add_conditional_edges(
        node,
        router,
        {
            "supervisor": "supervisor",
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            END: END
        }
    )


# ===================================
# Compile Graph
# ===================================

graph = workflow.compile()


# ===================================
# Visualize Graph
# ===================================

display(
    Image(graph.get_graph().draw_mermaid_png())
)


# ===================================
# Invoke Graph
# ===================================

response = graph.invoke({
    "messages": [
        HumanMessage(
            content="What are the benefits and risks of AI in healthcare?"
        )
    ],
    "next_agent": "",
    "research_data": "",
    "analysis": "",
    "final_report": "",
    "task_complete": False,
    "current_task": ""
})


# ===================================
# Display Agent Messages
# ===================================

for message in response["messages"]:
    message.pretty_print()


# ===================================
# Display Final Report
# ===================================

print(response["final_report"])