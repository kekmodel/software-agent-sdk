"""
ChatGPT 구독 + OpenHands SDK 통합 테스트
==========================================
LLM.subscription_login()으로 ChatGPT 구독 인증 → Agent 구동.
최초 실행 시 브라우저 로그인, 이후 ~/.openhands/auth/에 캐시.

실행: uv run python tutorials/test_chatgpt_sdk.py
"""

import os

from openhands.sdk import LLM, Agent, Conversation
from openhands.sdk.context import AgentContext

# ── 1. ChatGPT 구독 LLM 생성 ──
print("=" * 60)
print("Step 1: Create subscription LLM")
print("=" * 60)

MODEL = "gpt-5.4"
llm = LLM.subscription_login(vendor="openai", model=MODEL)

print(f"  model: {llm.model}")
print(f"  is_subscription: {llm.is_subscription}")
print(f"  stream: {llm.stream}")

# ── 2. Agent + Conversation ──
print("\n" + "=" * 60)
print("Step 2: Agent + Conversation")
print("=" * 60)

agent = Agent(
    llm=llm,
    tools=[],
    agent_context=AgentContext(
        system_message_suffix="Reply concisely in one sentence.",
    ),
)

workspace = os.path.join(os.getcwd(), "tutorials", "_sandbox")
os.makedirs(workspace, exist_ok=True)

conv = Conversation(agent=agent, workspace=workspace)
conv.send_message("What is 2 + 3? Reply with just the number.")
conv.run()

# ── 3. 결과 ──
print("\n" + "=" * 60)
print("Results")
print("=" * 60)

print(f"  Events: {len(conv.state.events)}")
for i, event in enumerate(conv.state.events):
    print(f"  [{i}] {type(event).__name__}: {str(event)[:120]}")

metrics = llm.metrics
print(f"\n  Cost: ${metrics.accumulated_cost:.4f}")
if metrics.accumulated_token_usage:
    print(f"  Tokens: {metrics.accumulated_token_usage.prompt_tokens} in / "
          f"{metrics.accumulated_token_usage.completion_tokens} out")
