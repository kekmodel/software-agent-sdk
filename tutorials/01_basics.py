"""
Tutorial 01: OpenHands SDK 기초
================================
- Conversation 생성, 메시지 전송, 실행
- 이벤트 로그 순회
- LLM 메트릭 확인

실행: uv run python tutorials/01_basics.py
"""

import os

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.sdk.event.llm_convertible.action import ActionEvent
from openhands.sdk.event.llm_convertible.observation import ObservationEvent
from openhands.sdk.event.llm_convertible.message import MessageEvent
from openhands.tools.terminal import TerminalTool
from openhands.tools.file_editor import FileEditorTool

# ── 1. LLM 설정 ──
# ChatGPT 구독 사용 (최초 실행 시 브라우저 로그인)
# 또는 LLM_API_KEY 환경변수로 API 키 직접 지정
api_key = os.getenv("LLM_API_KEY")

if api_key:
    model = os.getenv("LLM_MODEL", "openai/gpt-4o")
    llm = LLM(model=model, api_key=api_key)
else:
    llm = LLM.subscription_login(vendor="openai", model="gpt-5.4")

# ── 2. Agent 구성 ──
agent = Agent(
    llm=llm,
    tools=[
        Tool(name=TerminalTool.name),    # bash 실행
        Tool(name=FileEditorTool.name),  # 파일 읽기/쓰기/편집
    ],
)

# ── 3. Conversation 생성 및 실행 ──
workspace = os.path.join(os.getcwd(), "tutorials", "_sandbox")
os.makedirs(workspace, exist_ok=True)

conv = Conversation(agent=agent, workspace=workspace)
conv.send_message(
    "Create a file called hello.py that prints 'Hello from OpenHands SDK!' "
    "then run it with python."
)
conv.run()

# ── 4. 이벤트 로그 탐색 ──
print("\n" + "=" * 60)
print("EVENT LOG")
print("=" * 60)

for i, event in enumerate(conv.state.events):
    if isinstance(event, ActionEvent):
        print(f"\n[{i}] ACTION: {event.tool_name}")
        if event.thought:
            thought_text = " ".join(t.text for t in event.thought if hasattr(t, "text"))
            print(f"    Thought: {thought_text[:100]}...")
        if event.action:
            print(f"    Args: {str(event.action)[:150]}")
    elif isinstance(event, ObservationEvent):
        print(f"[{i}] OBSERVATION: {event.tool_name}")
        obs_text = str(event.observation)[:100]
        print(f"    Result: {obs_text}")
    elif isinstance(event, MessageEvent):
        role = getattr(event, "source", "unknown")
        print(f"\n[{i}] MESSAGE ({role})")

# ── 5. LLM 메트릭 ──
print("\n" + "=" * 60)
print("LLM METRICS")
print("=" * 60)
metrics = llm.metrics
print(f"  Total cost:    ${metrics.accumulated_cost:.4f}")
if metrics.accumulated_token_usage:
    print(f"  Input tokens:  {metrics.accumulated_token_usage.prompt_tokens:,}")
    print(f"  Output tokens: {metrics.accumulated_token_usage.completion_tokens:,}")

print("\nDone! Check tutorials/_sandbox/hello.py")
