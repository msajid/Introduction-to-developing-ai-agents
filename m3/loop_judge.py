"""Step 2: loop until an AI judge says the note meets your criteria.

Docs: https://learn.microsoft.com/en-us/agent-framework/agents/looping
"""

import asyncio
import warnings

from dotenv import load_dotenv

from agent_framework import Agent, AgentLoopMiddleware, JudgeVerdict
from agent_framework.openai import OpenAIChatClient

load_dotenv()
warnings.filterwarnings("ignore", message=".*experimental.*")  # agent looping is experimental

TICKET = (
    "Customer C102 says order 48213 ($129) arrived with a cracked screen. "
    "They sent a photo and would prefer store credit."
)
TASK = f"Write the case note for this ticket: {TICKET}"

INSTRUCTIONS = "You are the refund agent. Write case notes for the refund team. Keep them short."

# A predicate only checks that labels exist. "Next step: TBD" would pass.
# The judge checks what the note actually says.
CRITERIA = [
    "State the order ID, the decision, and the amount.",
    "Include the customer's preferred resolution.",
    "End with a concrete next step and a time frame.",
]


def show_verdict(response) -> JudgeVerdict:
    """Optional: print each verdict so you can watch the judge at work."""
    verdict = response.value if isinstance(response.value, JudgeVerdict) else JudgeVerdict.model_validate_json(response.text)
    print(f"\n\n[judge] answered={verdict.answered}: {verdict.reasoning}")
    return verdict


loop = AgentLoopMiddleware.with_judge(
    OpenAIChatClient(),  # the judge: use an endpoint you trust with the request and response
    criteria=CRITERIA,  # given to the agent and to the judge
    verdict_parser=show_verdict,
    max_iterations=3,  # judge loops default to 5
)


async def main() -> None:
    agent = Agent(client=OpenAIChatClient(), 
                  name="RefundAgent", 
                  instructions=INSTRUCTIONS, 
                  middleware=[loop])
    iteration, drafting = 1, True
    print(f"--- Iteration {iteration} ---")
    async for update in agent.run(TASK, session=agent.create_session(), stream=True):
        if update.role == "user":  # the judge's feedback starts a new iteration
            if drafting:
                iteration, drafting = iteration + 1, False
                print(f"\n--- Iteration {iteration} ---")
        elif update.text:
            drafting = True
            print(update.text, end="", flush=True)
    print(f"\n[result] ready for the refund team after {iteration} iterations, with no person involved.")


if __name__ == "__main__":
    asyncio.run(main())