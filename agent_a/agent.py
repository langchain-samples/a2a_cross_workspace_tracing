"""Agent A - The caller agent that communicates with Agent B via A2A.

Demonstrates how to propagate LangSmith distributed trace context through
the A2A protocol by including langsmith-trace and baggage HTTP headers
in A2A JSON-RPC requests. Supports cross-workspace tracing by sending
the caller's workspace ID so Agent B can route traces back.
"""

import os
import uuid

import httpx
import langsmith as ls
from langchain.messages import AIMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

AGENT_B_URL = "http://localhost:8000"
# In langgraph dev, assistant IDs are UUIDs derived from the graph name.
# This UUID corresponds to graph_id="agent".
AGENT_B_ASSISTANT_ID = "fe096781-5601-53d2-b2f6-0d3403f7e9ca"


@tool
def call_agent_b(message: str) -> str:
    """Call Agent B via the A2A protocol to get an answer.

    Use this tool when you need to ask Agent B a question. Agent B is a
    helpful assistant that can answer general questions.
    """
    # Get the current run tree to extract trace headers
    headers = {"Accept": "application/json", "Content-Type": "application/json"}

    run_tree = ls.get_current_run_tree()
    if run_tree:
        # Propagate trace context via HTTP headers.
        # to_headers() returns {"langsmith-trace": "...", "baggage": "..."}
        trace_headers = run_tree.to_headers()
        headers.update(trace_headers)

    # Send workspace info so Agent B can route traces to our workspace
    workspace_id = os.getenv("LANGSMITH_WORKSPACE_ID")
    if workspace_id:
        headers["langsmith-workspace-id"] = workspace_id
    project_name = os.getenv("LANGSMITH_PROJECT")
    if project_name:
        headers["langsmith-project"] = project_name

    # Build the A2A JSON-RPC request
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": message}],
                "messageId": str(uuid.uuid4()),
            }
        },
    }

    response = httpx.post(
        f"{AGENT_B_URL}/a2a/{AGENT_B_ASSISTANT_ID}",
        json=payload,
        headers=headers,
        timeout=60.0,
    )
    result = response.json()

    # Extract text from A2A response artifacts
    for artifact in result.get("result", {}).get("artifacts", []) or []:
        for part in artifact.get("parts", []) or []:
            if part.get("text"):
                return part["text"]

    # Fallback: check history for the last agent message
    for msg in reversed(result.get("result", {}).get("history", []) or []):
        if msg.get("role") == "agent":
            for part in msg.get("parts", []) or []:
                if part.get("text"):
                    return part["text"]

    return "(no response from Agent B)"


model = ChatOpenAI(model="gpt-4o-mini")
graph = create_agent(
    model,
    tools=[call_agent_b],
    system_prompt="You are Agent A, a helpful supervisor. When the user asks a question, use the call_agent_b tool to get Agent B's answer, then relay it back to the user.",
)
