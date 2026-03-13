"""
Tutorial 03: 이벤트 로그 기반 멀티페이즈 파이프라인
===================================================
- Phase 1: 에이전트가 DB를 탐색
- Phase 2: 탐색 경험(이벤트 로그)에서 구조화된 데이터 추출
- Phase 3: 깨끗한 컨텍스트에서 병렬 검증
- Condenser, 비용 추적, persistence 데모

실행: LLM_API_KEY=sk-... uv run python tutorials/03_pipeline_event_log.py
"""

import os
import sqlite3
import tempfile
import threading
from collections.abc import Sequence

from pydantic import Field

from openhands.sdk import (
    LLM,
    Action,
    Agent,
    Conversation,
    Observation,
    ToolDefinition,
    TextContent,
    ImageContent,
)
from openhands.sdk.context import AgentContext
from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.sdk.tool import Tool, ToolExecutor, register_tool
from openhands.sdk.event.llm_convertible.action import ActionEvent
from openhands.sdk.event.llm_convertible.observation import ObservationEvent


# ══════════════════════════════════════════════════════════
# SQL Tool (Tutorial 02에서 재사용)
# ══════════════════════════════════════════════════════════

class SQLAction(Action):
    query: str = Field(description="SQL query to execute")

class SQLObservation(Observation):
    columns: list[str] = Field(default_factory=list)
    rows: list[list] = Field(default_factory=list)
    row_count: int = 0
    error: str | None = None

    @property
    def to_llm_content(self) -> Sequence[TextContent | ImageContent]:
        if self.error:
            return [TextContent(text=f"SQL Error: {self.error}")]
        if not self.rows:
            return [TextContent(text=f"Query OK. {self.row_count} rows affected.")]
        header = " | ".join(self.columns)
        body = "\n".join(" | ".join(str(v) for v in row) for row in self.rows[:30])
        return [TextContent(text=f"{header}\n{body}\n({self.row_count} rows)")]

class SQLExecutor(ToolExecutor[SQLAction, SQLObservation]):
    def __init__(self, db_path: str):
        self.db_path = db_path

    def __call__(self, action: SQLAction, conversation=None) -> SQLObservation:  # noqa: ARG002
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute(action.query)
            if cursor.description:
                columns = [desc[0] for desc in cursor.description]
                rows = [list(row) for row in cursor.fetchall()]
                result = SQLObservation(columns=columns, rows=rows, row_count=len(rows))
            else:
                conn.commit()
                result = SQLObservation(row_count=cursor.rowcount)
            conn.close()
            return result
        except Exception as e:
            return SQLObservation(error=str(e))

class SQLTool(ToolDefinition[SQLAction, SQLObservation]):
    @classmethod
    def create(cls, conv_state, db_path: str = "") -> Sequence[ToolDefinition]:  # noqa: ARG003
        return [cls(
            description="Execute SQL queries to explore the database.",
            action_type=SQLAction,
            observation_type=SQLObservation,
            executor=SQLExecutor(db_path),
        )]


# ══════════════════════════════════════════════════════════
# 샘플 DB (좀 더 복잡한 관계)
# ══════════════════════════════════════════════════════════

def create_sample_db() -> str:
    db_path = os.path.join(tempfile.mkdtemp(), "company.db")
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE regions (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE offices (id INTEGER PRIMARY KEY, region_id INTEGER, city TEXT,
            FOREIGN KEY (region_id) REFERENCES regions(id));
        CREATE TABLE departments (id INTEGER PRIMARY KEY, office_id INTEGER, name TEXT,
            FOREIGN KEY (office_id) REFERENCES offices(id));
        CREATE TABLE employees (id INTEGER PRIMARY KEY, dept_id INTEGER, name TEXT,
            role TEXT, salary REAL,
            FOREIGN KEY (dept_id) REFERENCES departments(id));
        CREATE TABLE projects (id INTEGER PRIMARY KEY, dept_id INTEGER, name TEXT,
            budget REAL, status TEXT,
            FOREIGN KEY (dept_id) REFERENCES departments(id));
        CREATE TABLE assignments (employee_id INTEGER, project_id INTEGER,
            hours REAL, role TEXT,
            FOREIGN KEY (employee_id) REFERENCES employees(id),
            FOREIGN KEY (project_id) REFERENCES projects(id));

        INSERT INTO regions VALUES (1,'Asia-Pacific'),(2,'Europe'),(3,'Americas');
        INSERT INTO offices VALUES
            (1,1,'Tokyo'),(2,1,'Singapore'),(3,2,'London'),(4,2,'Berlin'),(5,3,'New York');
        INSERT INTO departments VALUES
            (1,1,'Engineering'),(2,1,'Sales'),(3,3,'Engineering'),
            (4,3,'Marketing'),(5,5,'Engineering'),(6,5,'Research');
        INSERT INTO employees VALUES
            (1,1,'Yuki','Senior Engineer',95000),
            (2,1,'Kenji','Engineer',78000),
            (3,2,'Mei','Sales Lead',82000),
            (4,3,'James','Principal Engineer',120000),
            (5,3,'Sarah','Engineer',88000),
            (6,4,'Tom','Marketing Director',105000),
            (7,5,'Alex','Staff Engineer',115000),
            (8,5,'Maria','Engineer',90000),
            (9,6,'David','Researcher',98000),
            (10,6,'Lisa','Senior Researcher',110000);
        INSERT INTO projects VALUES
            (1,1,'Platform Rewrite',200000,'active'),
            (2,3,'API Gateway',150000,'active'),
            (3,5,'ML Pipeline',300000,'active'),
            (4,6,'NLP Research',180000,'completed'),
            (5,4,'Brand Refresh',80000,'active'),
            (6,1,'Mobile App',120000,'planning');
        INSERT INTO assignments VALUES
            (1,1,160,'lead'),(2,1,200,'developer'),(2,6,40,'developer'),
            (4,2,180,'lead'),(5,2,160,'developer'),
            (7,3,200,'lead'),(8,3,180,'developer'),(9,3,80,'advisor'),
            (9,4,200,'lead'),(10,4,180,'researcher'),
            (6,5,120,'lead'),(3,5,40,'contributor'),
            (1,6,40,'advisor');
    """)
    conn.close()
    return db_path


# ══════════════════════════════════════════════════════════
# 이벤트 로그에서 SQL 탐색 경험 추출
# ══════════════════════════════════════════════════════════

def extract_sql_experience(conv: Conversation) -> list[dict]:
    """이벤트 로그를 순회하여 (thought, query, result) 트레이스 추출"""
    experience = []
    for event in conv.state.events:
        if isinstance(event, ActionEvent) and isinstance(getattr(event, "action", None), SQLAction):
            thought_text = ""
            if event.thought:
                thought_text = " ".join(
                    t.text for t in event.thought if hasattr(t, "text")
                )[:200]
            experience.append({
                "thought": thought_text,
                "query": event.action.query,
            })
        elif isinstance(event, ObservationEvent) and isinstance(
            getattr(event, "observation", None), SQLObservation
        ):
            if experience and "result" not in experience[-1]:
                obs = event.observation
                experience[-1]["result"] = {
                    "columns": obs.columns,
                    "rows": obs.rows[:5],
                    "row_count": obs.row_count,
                    "error": obs.error,
                }
    return experience


def format_experience(experience: list[dict]) -> str:
    """경험을 사람이 읽을 수 있는 형태로 포맷"""
    lines = []
    for i, step in enumerate(experience):
        lines.append(f"Step {i+1}:")
        if step.get("thought"):
            lines.append(f"  Reasoning: {step['thought']}")
        lines.append(f"  Query: {step['query']}")
        if "result" in step:
            r = step["result"]
            if r.get("error"):
                lines.append(f"  Error: {r['error']}")
            else:
                lines.append(f"  Result: {r['row_count']} rows, columns: {r['columns']}")
                for row in r.get("rows", [])[:3]:
                    lines.append(f"    {row}")
        lines.append("")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════
# 메인 파이프라인
# ══════════════════════════════════════════════════════════

def main():
    api_key = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    assert api_key, "LLM_API_KEY 또는 ANTHROPIC_API_KEY 환경변수를 설정하세요"

    model = os.getenv("LLM_MODEL", "anthropic/claude-sonnet-4-6")
    db_path = create_sample_db()
    workspace = os.path.join(os.getcwd(), "tutorials", "_sandbox")
    os.makedirs(workspace, exist_ok=True)

    # SQL 도구 등록
    register_tool("sql_explorer", lambda cs: SQLTool.create(cs, db_path=db_path))
    register_tool("sql_verifier", lambda cs: SQLTool.create(cs, db_path=db_path))

    # ── Phase 1: DB 탐색 ──
    print("=" * 60)
    print("PHASE 1: DB Exploration")
    print("=" * 60)

    explorer_llm = LLM(model=model, api_key=api_key, usage_id="explorer")

    # Condenser로 긴 탐색에서도 컨텍스트 관리
    condenser = LLMSummarizingCondenser(
        llm=explorer_llm.model_copy(update={"usage_id": "condenser"}),
        max_size=30,
        keep_first=2,
    )

    explorer_agent = Agent(
        llm=explorer_llm,
        tools=[Tool(name="sql_explorer")],
        condenser=condenser,
        agent_context=AgentContext(
            system_message_suffix=(
                "You are a database explorer. Your goal is to deeply understand "
                "this database by:\n"
                "1. First discover all tables and their schemas\n"
                "2. Then explore relationships via foreign keys\n"
                "3. Find an interesting fact that requires joining 3+ tables\n"
                "4. State your finding clearly at the end with the exact data"
            ),
        ),
    )

    explorer_conv = Conversation(
        agent=explorer_agent,
        workspace=workspace,
        persistence_dir=os.path.join(workspace, "phase1_persistence"),
    )
    explorer_conv.send_message(
        "Explore this database. Find which region has the most total project budget, "
        "and who are the project leads in that region."
    )
    explorer_conv.run()

    # 이벤트 로그에서 경험 추출
    experience = extract_sql_experience(explorer_conv)
    print(f"\nExtracted {len(experience)} SQL steps from event log")
    print(format_experience(experience))

    # ── Phase 2: 역추론 (경험 → 질문 생성) ──
    print("=" * 60)
    print("PHASE 2: Reverse Inference (generate questions)")
    print("=" * 60)

    generator_llm = LLM(model=model, api_key=api_key, usage_id="generator")
    generator_agent = Agent(
        llm=generator_llm,
        tools=[],  # 도구 없음 — 순수 추론
        agent_context=AgentContext(
            system_message_suffix=(
                "You generate natural language questions about databases. "
                "Given an exploration trace, reverse-engineer what question "
                "a user might ask that would require similar multi-hop SQL queries. "
                "Output exactly 3 questions, one per line, prefixed with Q1:, Q2:, Q3:"
            ),
        ),
    )

    gen_conv = Conversation(agent=generator_agent, workspace=workspace)
    gen_conv.send_message(
        f"Here is a database exploration trace:\n\n{format_experience(experience)}\n\n"
        "Generate 3 natural language questions that would require similar "
        "multi-table joins to answer."
    )
    gen_conv.run()

    # 마지막 메시지에서 질문 추출
    questions = []
    for event in reversed(list(gen_conv.state.events)):
        if hasattr(event, "content") and event.content:
            text = str(event.content)
            for line in text.split("\n"):
                line = line.strip()
                if line.startswith(("Q1:", "Q2:", "Q3:")):
                    questions.append(line[3:].strip())
            if questions:
                break

    if not questions:
        questions = ["Which region has the highest total project budget?"]
        print("(Fallback: using default question)")

    print(f"\nGenerated {len(questions)} questions:")
    for q in questions:
        print(f"  - {q}")

    # ── Phase 3: 병렬 검증 (pass@k) ──
    print("\n" + "=" * 60)
    print("PHASE 3: Parallel Verification (pass@3)")
    print("=" * 60)

    question = questions[0]
    k = 3
    results: dict[int, str] = {}

    def verify_one(idx: int):
        """깨끗한 컨텍스트에서 질문을 독립적으로 풀기"""
        v_llm = LLM(model=model, api_key=api_key, usage_id=f"verifier_{idx}")
        v_agent = Agent(
            llm=v_llm,
            tools=[Tool(name="sql_verifier")],
            agent_context=AgentContext(
                system_message_suffix=(
                    "Answer the database question using SQL. "
                    "State your final answer clearly."
                ),
            ),
        )
        v_conv = Conversation(agent=v_agent, workspace=workspace)
        v_conv.send_message(question)
        v_conv.run()

        # 마지막 이벤트에서 답변 추출
        for event in reversed(list(v_conv.state.events)):
            if hasattr(event, "content") and event.content:
                results[idx] = str(event.content)[:300]
                return
        results[idx] = "(no answer)"

    # 병렬 실행
    threads = [threading.Thread(target=verify_one, args=(i,)) for i in range(k)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"\nQuestion: {question}")
    print(f"\nResults from {k} independent verifiers:")
    for idx, answer in sorted(results.items()):
        print(f"\n  Verifier {idx}: {answer[:200]}...")

    # ── 비용 요약 ──
    print("\n" + "=" * 60)
    print("COST SUMMARY")
    print("=" * 60)
    print(f"  Explorer:  ${explorer_llm.metrics.accumulated_cost:.4f}")
    print(f"  Generator: ${generator_llm.metrics.accumulated_cost:.4f}")
    total_verifier = 0.0
    for idx in range(k):
        # verifier LLMs were local to verify_one, cost tracked there
        pass
    combined = conv_stats_cost(explorer_conv) + conv_stats_cost(gen_conv)
    print(f"  (Explorer + Generator combined via ConversationStats: ${combined:.4f})")


def conv_stats_cost(conv: Conversation) -> float:
    """Conversation의 통합 비용 추출"""
    try:
        return conv.conversation_stats.get_combined_metrics().accumulated_cost
    except Exception:
        return 0.0


if __name__ == "__main__":
    main()
