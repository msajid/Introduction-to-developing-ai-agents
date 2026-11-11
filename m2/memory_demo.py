"""Multi-turn sessions, persistent history, and a context provider.

Run:  python memory_demo.py          (two turns in one session, then save it)
      python memory_demo.py resume   (restore the saved session and continue)
"""
import asyncio
import json
import sys
import warnings
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from agent_framework import (Agent, AgentSession, ContextProvider,
                             FileHistoryProvider, SessionContext)
from agent_framework.openai import OpenAIChatClient

load_dotenv()
warnings.filterwarnings("ignore", message=".*experimental.*")

SESSION_FILE = Path("session.json")
PROFILES = {"C-102": {"name": "Priya", "tier": "Gold"}}  # stands in for your CRM


class CustomerProfileProvider(ContextProvider):
    """Adds the signed-in customer's profile, and remembers their refund preference."""

    def __init__(self, customer_id: str) -> None:
        super().__init__("customer-profile")
        self.customer_id = customer_id  # from your app's sign-in, never from the chat

    async def before_run(self, *, agent: Any, session: AgentSession,
                         context: SessionContext, state: dict[str, Any]) -> None:
        profile = PROFILES[self.customer_id]
        note = f"Customer: {profile['name']}, {profile['tier']} tier."
        if preference := state.get("refund_preference"):
            note += f" Prefers {preference} for refunds."
        context.extend_instructions(self.source_id, note)

    async def after_run(self, *, agent: Any, session: AgentSession,
                        context: SessionContext, state: dict[str, Any]) -> None:
        for message in context.input_messages:
            if "store credit" in (message.text or "").lower():
                state["refund_preference"] = "store credit"


agent = Agent(
    client=OpenAIChatClient(),
    name="RefundAgent",
    instructions="You are a friendly refund assistant for an online store. Keep replies short.",
    default_options={"store": False},  # your app owns the history, not OpenAI
    context_providers=[
        FileHistoryProvider("history"),          # short-term memory, saved to disk
        CustomerProfileProvider("C-102"),        # long-term facts from trusted sources
    ],
)


async def chat(session: AgentSession, text: str) -> None:
    result = await agent.run(text, session=session)
    print(f"Customer: {text}\nAgent: {result.text}\n")


async def first_visit() -> None:
    session = agent.create_session()
    await chat(session, "Hi, order 48213 arrived damaged. I'd prefer store credit.")
    await chat(session, "Which order were we talking about?")
    SESSION_FILE.write_text(json.dumps(session.to_dict()))
    print(f"Session saved to {SESSION_FILE}")


async def resume() -> None:
    session = AgentSession.from_dict(json.loads(SESSION_FILE.read_text()))
    await chat(session, "I'm back. What did we agree on for my refund?")


if __name__ == "__main__":
    asyncio.run(resume() if sys.argv[1:] == ["resume"] else first_visit())