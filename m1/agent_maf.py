"""The same refund agent, built with Microsoft Agent Framework.

Run:  python agent_maf.py          (complete response)
      python agent_maf.py stream   (streamed response)
"""
import asyncio
import sys
from typing import Annotated

from dotenv import load_dotenv
from pydantic import Field
from agent_framework import Agent, tool
from agent_framework.openai import OpenAIChatClient

load_dotenv()  # Agent Framework doesn't load .env files for you

SYSTEM = """You are a refund assistant for Globomantics.
Goal: resolve refund requests end to end.
Rules:
- Always look up the order before you decide.
- Approve only delivered orders under $500.
- Never invent order details.
Reply to the customer in two or three friendly sentences."""

TICKET = "Order 48213 arrived damaged. Can I get a refund?"


@tool(approval_mode="never_require")  # read-only, safe to auto-run
def get_order(
    order_id: Annotated[str, Field(description="The order ID")],
) -> str:
    """Look up an order by its ID."""
    print(f"  [tool] get_order({order_id!r})")
    return f"Order {order_id}: delivered, total $129.00"


client = OpenAIChatClient()  # reads OPENAI_API_KEY and OPENAI_MODEL
agent = Agent(client=client, name="RefundAgent", instructions=SYSTEM,
              tools=[get_order])


async def run_complete() -> None:
    result = await agent.run(TICKET)
    print(result.text)


async def run_streaming() -> None:
    stream = agent.run(TICKET, stream=True)
    async for update in stream:
        for content in update.contents:
            # The last text chunk repeats the whole reply ("replace"), so skip it
            if content.type == "text" and content.merge_mode == "append":
                print(content.text, end="", flush=True)
    final = await stream.get_final_response()  # full response, no second run
    print(f"\n\n({len(final.text)} characters in the final response)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    asyncio.run(run_streaming() if mode == "stream" else run_complete())