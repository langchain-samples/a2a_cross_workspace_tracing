"""Agent B - The callee agent that receives A2A requests.

Uses a context manager to accept distributed trace context from the caller,
with cross-workspace tracing support. When the caller sends a workspace ID,
traces are routed to the caller's workspace using a cross-workspace Client,
so the full distributed trace appears unified in one place.
"""

import os
from contextlib import contextmanager

from langsmith import Client, tracing_context
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

model = ChatOpenAI(model="gpt-4o-mini")

compiled_graph = create_agent(model, tools=[])

# Cross-workspace API key — must have access to the caller's workspace
_cross_workspace_key = os.getenv("LS_CROSS_WORKSPACE_KEY")


@contextmanager
def graph(config):
    """Context manager that enables distributed tracing across workspaces.

    The LangGraph API server automatically extracts HTTP headers into
    config["configurable"]. When the caller includes:
      - langsmith-trace: parent trace context (for nesting)
      - langsmith-workspace-id: caller's workspace ID (for cross-workspace routing)
      - langsmith-project: caller's project name

    If a workspace ID is provided and a cross-workspace key is available,
    traces are written to the caller's workspace so the full trace is unified.
    """
    conf = config.get("configurable", {})

    parent = conf.get("langsmith-trace")
    project_name = conf.get("langsmith-project")
    caller_workspace_id = conf.get("langsmith-workspace-id")

    if caller_workspace_id and _cross_workspace_key:
        # Route traces to the caller's workspace
        client = Client(
            api_key=_cross_workspace_key,
            api_url="https://api.smith.langchain.com",
            workspace_id=caller_workspace_id,
        )
        with tracing_context(
            parent=parent,
            client=client,
            project_name=project_name,
        ):
            yield compiled_graph
    else:
        # Fallback: same-workspace tracing (original behavior)
        with tracing_context(
            parent=parent,
            project_name=project_name,
        ):
            yield compiled_graph
