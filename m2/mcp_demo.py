"""Version 1: connect the refund agent to the MCP server with ALL tools exposed.

Run:  python mcp_demo_all.py
"""
import asyncio
import sys

from dotenv import load_dotenv
from agent_framework import Agent, MCPStdioTool, Message
from agent_framework.openai import OpenAIChatClient

load_dotenv()  # loads OPENAI_API_KEY and OPENAI_MODEL

SYSTEM = """You are a refund assistant for Globomantics.
Help customers with damaged or missing orders.
Look up the order and check the refund policy before you issue a refund.
Never invent order details."""


def ask_supervisor(name: str, arguments) -> bool:
    """Stand-in for your approval UI: ask in the terminal."""
    return input(f"\n  Approve {name}({arguments})? [y/N] ").strip().lower() == "y"


async def ask(agent: Agent, ticket: str) -> None:
    print(f"\nCustomer: {ticket}")
    session = agent.create_session()
    result = await agent.run(ticket, session=session)
    while result.user_input_requests:  # the run paused for approval
        request = result.user_input_requests[0]
        approved = ask_supervisor(request.function_call.name, request.function_call.arguments)
        reply = Message(role="user", contents=[request.to_function_approval_response(approved)])
        result = await agent.run(reply, session=session)
    print(f"Agent: {result.text}")


async def main() -> None:
    orders_mcp = MCPStdioTool(
        name="orders",
        command=sys.executable,
        args=["mcp_server.py"],
        # No allowed_tools: the agent gets EVERY tool the server offers
        approval_mode={"always_require_approval": ["issue_refund", "cancel_order"],
                       "default": "never_require"},
        allowed_tools=["get_order", "list_orders", "check_refund_policy", "issue_refund", "cancel_order"],
        
    )
    async with (
        orders_mcp,
        Agent(client=OpenAIChatClient(), name="RefundAgent", instructions=SYSTEM,
              tools=[orders_mcp]) as agent,
    ):
        print("Tools the model sees:", [f.name for f in orders_mcp.functions])
        await ask(agent, "cancel order 48213")


if __name__ == "__main__":
    asyncio.run(main())