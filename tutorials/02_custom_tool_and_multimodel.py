"""
Tutorial 02: 커스텀 도구 + 멀티모델
====================================
- 커스텀 도구 정의 (Action/Observation/Executor/ToolDefinition)
- 여러 LLM 프로바이더 사용
- 이벤트 로그에서 구조화된 데이터 추출

실행: ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run python tutorials/02_custom_tool_and_multimodel.py
"""

import os
import sqlite3
import tempfile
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
from openhands.sdk.tool import Tool, ToolExecutor, register_tool
from openhands.sdk.event.llm_convertible.action import ActionEvent
from openhands.sdk.event.llm_convertible.observation import ObservationEvent


# ══════════════════════════════════════════════════════════
# Part 1: 커스텀 SQL 도구 정의
# ══════════════════════════════════════════════════════════

# Step 1: Action (입력 스키마)
class SQLAction(Action):
    """Execute a SQL query against the database."""
    query: str = Field(description="SQL query to execute")


# Step 2: Observation (출력 스키마)
class SQLObservation(Observation):
    """Result of a SQL query."""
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
        # 테이블 형식으로 포맷
        header = " | ".join(self.columns)
        separator = "-" * len(header)
        body = "\n".join(" | ".join(str(v) for v in row) for row in self.rows[:50])
        more = f"\n... ({self.row_count - 50} more rows)" if self.row_count > 50 else ""
        return [TextContent(text=f"{header}\n{separator}\n{body}{more}")]


# Step 3: Executor (실행 로직)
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
                result = SQLObservation(
                    columns=columns, rows=rows, row_count=len(rows)
                )
            else:
                conn.commit()
                result = SQLObservation(row_count=cursor.rowcount)
            conn.close()
            return result
        except Exception as e:
            return SQLObservation(error=str(e))


# Step 4: ToolDefinition (조립)
class SQLTool(ToolDefinition[SQLAction, SQLObservation]):
    """SQL query tool for database exploration."""

    @classmethod
    def create(cls, conv_state, db_path: str = "") -> Sequence[ToolDefinition]:  # noqa: ARG003
        return [
            cls(
                description="Execute SQL queries against the SQLite database. "
                            "Use this to explore tables, relationships, and data.",
                action_type=SQLAction,
                observation_type=SQLObservation,
                executor=SQLExecutor(db_path),
            )
        ]


# ══════════════════════════════════════════════════════════
# Part 2: 샘플 DB 생성
# ══════════════════════════════════════════════════════════

def create_sample_db() -> str:
    """멀티홉 조인이 필요한 샘플 DB 생성"""
    db_path = os.path.join(tempfile.mkdtemp(), "sample.db")
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, budget REAL);
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER,
            salary REAL, hire_date TEXT,
            FOREIGN KEY (dept_id) REFERENCES departments(id)
        );
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY, name TEXT, lead_id INTEGER,
            dept_id INTEGER, status TEXT,
            FOREIGN KEY (lead_id) REFERENCES employees(id),
            FOREIGN KEY (dept_id) REFERENCES departments(id)
        );
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY, project_id INTEGER,
            assignee_id INTEGER, title TEXT, hours_spent REAL,
            FOREIGN KEY (project_id) REFERENCES projects(id),
            FOREIGN KEY (assignee_id) REFERENCES employees(id)
        );

        INSERT INTO departments VALUES
            (1, 'Engineering', 500000),
            (2, 'Marketing', 200000),
            (3, 'Research', 350000);

        INSERT INTO employees VALUES
            (1, 'Alice', 1, 120000, '2020-01-15'),
            (2, 'Bob', 1, 110000, '2021-03-20'),
            (3, 'Charlie', 2, 95000, '2019-07-01'),
            (4, 'Diana', 3, 130000, '2018-11-10'),
            (5, 'Eve', 3, 105000, '2022-06-15'),
            (6, 'Frank', 1, 98000, '2023-01-08');

        INSERT INTO projects VALUES
            (1, 'Project Alpha', 1, 1, 'active'),
            (2, 'Campaign Beta', 3, 2, 'active'),
            (3, 'Research Gamma', 4, 3, 'completed'),
            (4, 'Project Delta', 2, 1, 'active');

        INSERT INTO tasks VALUES
            (1, 1, 1, 'Design API', 40),
            (2, 1, 2, 'Implement backend', 80),
            (3, 1, 6, 'Write tests', 30),
            (4, 2, 3, 'Create content', 50),
            (5, 3, 4, 'Run experiments', 120),
            (6, 3, 5, 'Analyze results', 90),
            (7, 4, 2, 'Setup CI/CD', 35),
            (8, 4, 6, 'Deploy service', 25);
    """)
    conn.close()
    print(f"Sample DB created at: {db_path}")
    return db_path


# ══════════════════════════════════════════════════════════
# Part 3: 에이전트 실행 + 이벤트 분석
# ══════════════════════════════════════════════════════════

def run_with_model(model_name: str, api_key: str, db_path: str, question: str):
    """하나의 모델로 에이전트를 실행하고 결과를 반환"""
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")

    # 도구 등록 (모델별 고유 이름으로)
    tool_name = f"sql_{model_name.replace('/', '_')}"
    register_tool(tool_name, lambda conv_state: SQLTool.create(conv_state, db_path=db_path))

    llm = LLM(model=model_name, api_key=api_key, usage_id=model_name)

    from openhands.sdk.context import AgentContext
    agent = Agent(
        llm=llm,
        tools=[Tool(name=tool_name)],
        agent_context=AgentContext(
            system_message_suffix=(
                "You are a database analyst. Use SQL queries to answer questions. "
                "Think step by step. Show your reasoning."
            ),
        ),
    )

    workspace = os.path.join(os.getcwd(), "tutorials", "_sandbox")
    os.makedirs(workspace, exist_ok=True)

    conv = Conversation(agent=agent, workspace=workspace)
    conv.send_message(question)
    conv.run()

    # 이벤트 로그에서 SQL 쿼리와 결과 추출
    sql_trace = []
    for event in conv.state.events:
        if isinstance(event, ActionEvent) and event.action and isinstance(event.action, SQLAction):
            sql_trace.append({"query": event.action.query})
        elif isinstance(event, ObservationEvent) and isinstance(event.observation, SQLObservation):
            if sql_trace:
                sql_trace[-1]["result"] = {
                    "columns": event.observation.columns,
                    "rows": event.observation.rows[:5],
                    "row_count": event.observation.row_count,
                }

    # 결과 출력
    print(f"\nSQL Queries executed: {len(sql_trace)}")
    for i, step in enumerate(sql_trace):
        print(f"  [{i+1}] {step['query']}")
        if "result" in step:
            print(f"      → {step['result']['row_count']} rows")

    metrics = llm.metrics
    prompt_tok = metrics.accumulated_token_usage.prompt_tokens if metrics.accumulated_token_usage else 0
    comp_tok = metrics.accumulated_token_usage.completion_tokens if metrics.accumulated_token_usage else 0
    print(f"\nCost: ${metrics.accumulated_cost:.4f}")
    print(f"Tokens: {prompt_tok:,} in / {comp_tok:,} out")

    return {
        "model": model_name,
        "sql_count": len(sql_trace),
        "trace": sql_trace,
        "cost": metrics.accumulated_cost,
        "tokens": prompt_tok + comp_tok,
    }


if __name__ == "__main__":
    db_path = create_sample_db()

    # 멀티홉 질문: departments → employees → projects → tasks 조인 필요
    question = (
        "Which department has the highest total hours spent across all its projects? "
        "Show the department name, total hours, and the number of projects."
    )

    results = []

    # 사용 가능한 모델로 실행
    anthropic_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if anthropic_key:
        r = run_with_model("anthropic/claude-sonnet-4-6", anthropic_key, db_path, question)
        results.append(r)

    if openai_key:
        r = run_with_model("openai/gpt-4o", openai_key, db_path, question)
        results.append(r)

    if not results:
        print("ERROR: ANTHROPIC_API_KEY 또는 OPENAI_API_KEY를 설정하세요")
        exit(1)

    # 비교 요약
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    for r in results:
        print(f"  {r['model']:40s} | queries: {r['sql_count']} | "
              f"cost: ${r['cost']:.4f} | tokens: {r['tokens']:,}")
