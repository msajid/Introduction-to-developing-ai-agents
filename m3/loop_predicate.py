"""Step 1: loop until YOUR code says the note is complete.

Docs: https://learn.microsoft.com/en-us/agent-framework/agents/looping
"""

import asyncio
import warnings

from dotenv import load_dotenv

from agent_framework import Agent, AgentLoopMiddleware
from agent_framework.openai import OpenAIChatClient

load_dotenv()
warnings.filterwarnings("ignore", message=".*experimental.*")  # agent looping is experimental

TICKET = (
    "Customer C102 says order 48213 ($129) arrived with a cracked screen. "
    "They sent a photo and would prefer store credit."
)
TASK = f"Write the case note for this ticket: {TICKET}"

INSTRUCTIONS = "You are the refund agent. Write case notes for the refund team. Keep them short."

REQUIRED = ["Order:", "Decision:", "Amount:", "Next step:"]


def note_incomplete(*, last_result, **kwargs):
    """Return True to continue, False to stop, or (True, feedback) to say what to fix."""
    missing = [field for field in REQUIRED if field not in last_result.text]
    if not missing:
        print("\n\n[check] every required field is there")
        return False
    print(f"\n\n[check] missing: {', '.join(missing)}")
    return True, f"Your note is missing {', '.join(missing)}. Rewrite it with each one on its own line."


def send_feedback(*, feedback=None, **kwargs):
    """The next input: the predicate's feedback. Without this, the agent gets a generic nudge."""
    return feedback


loop = AgentLoopMiddleware(
    note_incomplete,
    next_message=send_feedback,
    max_iterations=3,  # always bound the loop (default is 10)
)


def is_text_delta(update) -> bool:
    """True for streamed text chunks. OpenAI also re-sends the full text in a final 'done' event."""
    raw = getattr(update.raw_representation, "raw_representation", None)
    return getattr(raw, "type", None) == "response.output_text.delta"


async def main() -> None:
    agent = Agent(client=OpenAIChatClient(), 
                  name="RefundAgent", 
                  instructions=INSTRUCTIONS, 
                  middleware=[loop])
    iteration, drafting = 1, True
    print(f"--- Iteration {iteration} ---")
    # Stream so you see each draft, then the check on it.
    async for update in agent.run(TASK, session=agent.create_session(), stream=True):
        if update.role == "user":  # the loop's next message starts a new iteration
            if drafting:
                iteration, drafting = iteration + 1, False
                print(f"\n--- Iteration {iteration} ---")
        elif update.text and is_text_delta(update):
            drafting = True
            print(update.text, end="", flush=True)
    print(f"\n[result] ready for the refund team after {iteration} iterations, with no person involved.")


if __name__ == "__main__":
    asyncio.run(main())