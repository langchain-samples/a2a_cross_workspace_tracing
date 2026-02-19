"""Test script for A2A distributed tracing.

Prerequisites:
  1. Start Agent B (port 8000):
     cd a2a_tracing/agent_b && uv sync && uv run langgraph dev --port 8000 --no-browser

  2. Start Agent A (port 2024):
     cd a2a_tracing/agent_a && uv sync && uv run langgraph dev --port 2024 --no-browser

  3. Run this script:
     cd a2a_tracing && uv run python test_a2a_tracing.py

After running, check LangSmith for a unified trace where Agent B's execution
appears nested under Agent A's trace.
"""

import asyncio
import os

from dotenv import load_dotenv
from langgraph_sdk import get_client

load_dotenv(dotenv_path="../.env")


async def main():
    # Connect to Agent A's LangGraph server
    agent_a_client = get_client(url="http://localhost:2024")

    # Create a thread and invoke Agent A
    thread = await agent_a_client.threads.create()
    print(f"Thread ID: {thread['thread_id']}")

    print("\nSending request to Agent A (which will call Agent B via A2A)...\n")

    result = await agent_a_client.runs.wait(
        thread["thread_id"],
        "agent",
        input={
            "messages": [
                {
                    "role": "user",
                    "content": "Ask Agent B: What are the three laws of robotics?",
                }
            ]
        },
    )

    # Print the final response
    final_message = result["messages"][-1]
    print(f"Final response:\n{final_message['content']}")
    print("\nCheck LangSmith for unified traces!")
    print(f"Project: {os.getenv('LANGSMITH_PROJECT', 'default')}")


if __name__ == "__main__":
    asyncio.run(main())
