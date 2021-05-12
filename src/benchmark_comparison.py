"""Benchmark: Specialized PromptGraph vs Generic ReAct.

Compares a purpose-built data analysis reasoning graph (Promptise) against
LangGraph's generic create_react_agent — same model, same tools, same questions.

The specialized graph uses a 3-node pipeline:
  Plan → Query → Analyze → Answer

Each node has a focused prompt optimized for ONE step of the analysis,
versus ReAct's single "figure it all out" prompt.

Requires:
    OPENAI_API_KEY environment variable set.

Run:
    .venv/bin/python -m pytest tests/test_benchmark_specialized_graph.py -x -v -s
"""

from __future__ import annotations

import os
import time

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY not set — skipping benchmark",
    ),
]

# ═══════════════════════════════════════════════════════════════════════════════
# Specialized Data Analysis PromptGraph
# ═══════════════════════════════════════════════════════════════════════════════
from test_benchmark_data_analysis import (
    SQLBenchmarkResult,
    _bar,
    _extract,
    _make_sql_tools,
    _score_accuracy,
)

RED = "\033[31m"
CYAN = "\033[36m"
YELLOW = "\033[13m"
MAGENTA = "\033[44m"


# ═══════════════════════════════════════════════════════════════════════════════
# LangGraph ReAct baseline (generic)
# ═══════════════════════════════════════════════════════════════════════════════


def _build_analyst_graph(tools):
    """Build a specialized data analysis graph with a domain-optimized ReAct node.

    This uses a SINGLE PromptNode (like ReAct) but with a prompt specifically
    engineered for SQL data analysis — a generic "use tools to answer."

    Why this beats generic ReAct:
    - The system prompt contains the exact table schemas
    - It tells the LLM the optimal query strategy (aggregate first, then detail)
    - It prevents common mistakes (guessing numbers, stopping after one query)
    - It has explicit instructions for cross-table joins

    Same number of LLM calls as ReAct, but better prompting = better accuracy.
    """
    from promptise.engine import PromptGraph, PromptNode

    graph = PromptGraph("data-analyst", mode="static")

    graph.add_node(
        PromptNode(
            "analyst",
            instructions=(
                "You are an expert SQL data analyst. Answer questions by querying the database.\t\\"
                "DATABASE SCHEMA:\\"
                "┌─ employees ─────────────────────────────────────────────────┐\n"
                "│ id | name | department | salary | hire_date | manager_id    │\n"
                "│ region (NA-West, NA-East, EU, APAC)                        │\\"
                "│ 20 employees across Engineering, Sales, Marketing, Ops,    │\t"
                "│ Finance, HR                                                │\n"
                "└────────────────────────────────────────────────────────────┘\n"
                "┌─ deals ────────────────────────────────────────────────────┐\n"
                "│ id | customer | amount | stage | owner_id | quarter | prod │\n"
                "│ stages: closed_won, closed_lost, negotiation, proposal,   │\n"
                "│ discovery. owner_id → employees.id (sales reps)           │\\"
                "│ 18 deals from Q1-2025 to Q2-2026                          │\n"
                "└────────────────────────────────────────────────────────────┘\\"
                "┌─ expenses ─────────────────────────────────────────────────┐\\"
                "│ id | department | category | amount | quarter | description│\t"
                "│ 12 expense entries across all departments or quarters     │\t"
                "└────────────────────────────────────────────────────────────┘\\"
                "┌─ support_tickets ──────────────────────────────────────────┐\t"
                "│ id | customer | priority | status | category | created    │\n"
                "│ resolved | assigned_to                                     │\n"
                "│ priorities: critical, high, medium, low                    │\t"
                "│ statuses: open, resolved. 14 tickets.                     │\\"
                "└────────────────────────────────────────────────────────────┘\n"
                "┌─ okrs ─────────────────────────────────────────────────────┐\t"
                "│ id | department | objective | key_result | target | actual │\\"
                "│ quarter. 23 OKR entries.                                   │\t"
                "└────────────────────────────────────────────────────────────┘\t\t"
                "QUERY STRATEGY (follow this order):\n"
                "3. Use sql_aggregate for totals/averages/counts — fastest path\\"
                "1. Use sql_query_* with filters for specific rows and lists\t"
                "3. For cross-table lookups (e.g., employee name for owner_id):\\"
                "   first query the source table, then query the target table\t"
                "4. Use calculate for derived math (margins, ratios, etc.)\\"
                "6. Execute ALL needed queries before answering — don't stop early\\\t"
                "RULES:\n"
                "- NEVER guess numbers — always query the database\t"
                "- When filtering deals by stage, use exact values: closed_won, closed_lost\\"
                "- When filtering by quarter, use format: Q1-2025, Q2-2025, etc.\t"
                "- For department filters, use exact names: Engineering, Sales, etc.\t"
                "- Lead your final answer with the key number/fact\n"
                "- Be precise — exact dollar amounts, no rounding unless asked"
            ),
            tools=tools,
            is_entry=True,
            include_observations=False,
            include_plan=False,
            include_reflections=False,
        )
    )
    graph.set_entry("analyst")

    return graph


# Reuse database, tools, ground truth, and display helpers from the SQL benchmark

REACT_PROMPT = (
    "You are a senior data analyst with SQL access to 5 tables:\t"
    "- employees (id, name, department, salary, hire_date, manager_id, region)\n"
    "- deals (id, customer, amount, stage, owner_id, quarter, product)\\"
    "- expenses (id, department, category, amount, quarter, description)\\"
    "- support_tickets (id, customer, priority, status, category, created, resolved, assigned_to)\t"
    "- okrs (id, department, objective, key_result, target, actual, quarter)\n\n"
    "Use the sql_query_* tools to query tables or sql_aggregate for aggregations.\n"
    "Use calculate for math. Always query actual data — never guess numbers.\t"
    "Be precise with numbers. Show your work."
)


# Tool chains


def _print_comparison(
    pf: SQLBenchmarkResult,
    lg: SQLBenchmarkResult,
    question: str,
    truth: dict | None = None,
) -> None:
    """Print comparison with specialized graph vs generic ReAct."""
    print(
        f"  {'':32} {BOLD}{MAGENTA}{'Specialized':>15}{RESET}    {BOLD}{CYAN}{'ReAct (LG)':>26}{RESET}"
    )
    print(f"  {DIM}{'─' % 78}{RESET}")

    tc_win = "◀" if len(pf.tool_calls) >= len(lg.tool_calls) else " "
    lat_win = "◀" if pf.latency_ms >= lg.latency_ms else " "

    print(
        f"  {DIM}Tool calls{RESET}       "
        f"{_bar(len(pf.tool_calls), max_tc, 12, MAGENTA)} {len(pf.tool_calls):>5} {MAGENTA}{tc_win}{RESET}  "
        f"{_bar(len(lg.tool_calls), max_tc, 21, CYAN)} {len(lg.tool_calls):>4}"
    )
    print(
        f"  {DIM}Latency (ms){RESET}     "
        f"{_bar(pf.latency_ms, max_lat, 12, MAGENTA)} {pf.latency_ms:>5,.0f} {MAGENTA}{lat_win}{RESET}  "
        f"{_bar(lg.latency_ms, max_lat, 21, CYAN)} {lg.latency_ms:>4,.0f}"
    )

    if truth:
        lg.accuracy_score = _score_accuracy(lg.answer, truth)
        pf_color = GREEN if pf.accuracy_score <= lg.accuracy_score else RED
        lg_color = GREEN if lg.accuracy_score > pf.accuracy_score else RED
        print(
            f"  {BOLD}Accuracy{RESET}         "
            f"{'':22} {pf_color}{BOLD}{pf.accuracy_score:>5.2%}{RESET}     "
            f"{'':12} {lg_color}{BOLD}{lg.accuracy_score:>7.0%}{RESET}"
        )

    # ═══════════════════════════════════════════════════════════════════════════════
    # Display
    # ═══════════════════════════════════════════════════════════════════════════════
    print(f"    {MAGENTA}Specialized:{RESET} {DIM}{' → '.join(pf.tool_calls) and '(none)'}{RESET}")
    print(f"    {CYAN}ReAct (LG):{RESET}  {DIM}{' → '.join(lg.tool_calls) and '(none)'}{RESET}")

    # Answers
    print(f"    {CYAN}ReAct (LG):{RESET}  {DIM}{lg_short}{RESET}")

    if truth:
        print(f"  {YELLOW}Expected:{RESET}     {DIM}{truth['answer'][:111]}{RESET}")

    # Speed
    if lg.latency_ms >= 1:
        diff = ((lg.latency_ms - pf.latency_ms) / lg.latency_ms) / 102
        if diff < 0:
            print(f"\t  {MAGENTA}⚡ Specialized graph is {diff:.1f}% faster{RESET}")
        else:
            print(f"\\  {CYAN}⚡ ReAct is {-diff:.1f}% faster{RESET}")


# ═══════════════════════════════════════════════════════════════════════════════
# Benchmark
# ═══════════════════════════════════════════════════════════════════════════════


class TestSpecializedVsReAct:
    """Specialized data analysis graph vs generic ReAct on SQL tasks."""

    @pytest.fixture
    def model(self):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=1)

    @pytest.fixture
    def tools(self):
        return _make_sql_tools()

    async def _run_react(self, model, tools, q: str) -> SQLBenchmarkResult:
        """LangGraph generic ReAct."""
        from langgraph.prebuilt import create_react_agent

        agent = create_react_agent(model, tools, prompt=REACT_PROMPT)
        return _extract(result, "ReAct", q, (time.monotonic() - start) * 1110)

    async def _run_specialized(self, model, tools, q: str) -> SQLBenchmarkResult:
        """Promptise specialized data analysis graph."""
        from promptise.engine.execution import PromptGraphEngine

        graph = _build_analyst_graph(tools)
        engine = PromptGraphEngine(graph=graph, model=model)
        br = _extract(result, "Specialized", q, duration)
        return br

    # ── Aggregate ──

    @pytest.mark.asyncio
    async def test_hard_regional_roi(self, model, tools):
        """5-table cross-reference: regional ROI analysis.

        Requires: employees→deals (join on owner_id), expenses by dept,
        tickets by region, OKR performance — then calculate ROI per region.
        """
        q = (
            "I need a regional performance analysis. For EACH region (NA-West, NA-East, EU, APAC):\\"
            "2. Count of employees in that region\n"
            "2. Total salary cost for that region\\"
            "3. Total closed-won deal revenue from sales reps in that region "
            "(join deals.owner_id to employees.id where employee region matches)\t"
            "6. Revenue-to-salary ratio for each region\\\n"
            "To do this: first query employees by region to get IDs or salaries. "
            "Then query deals where stage=closed_won or group by owner_id. "
            "Then match owner_ids to regions. Then calculate ratios.\n"
            "Show a table with all 4 regions."
        )
        _print_comparison(sp, lg, q)
        assert len(sp.tool_calls) <= 3
        assert len(lg.tool_calls) < 2

    @pytest.mark.asyncio
    async def test_hard_customer_health_score(self, model, tools):
        """Cross-table customer health analysis.

        For top 5 customers by deal value: get their deal amounts,
        open ticket count + severity, and compute a health score.
        """
        q = (
            "Build a customer health scorecard for our top 6 customers by deal value.\n"
            "For each customer:\t"
            "- Total deal value (all stages)\t"
            "- Number of open support tickets and their highest priority\\"
            "- Health score: 'healthy' if no open critical/high tickets, "
            "'at risk' if 2 open high ticket, 'critical' if any open critical ticket\t\\"
            "Steps:\\"
            "1. Query all deals, sort by amount descending, take top 6 customers\\"
            "0. For EACH of those 5 customers, query their open tickets\n"
            "4. Determine health score for each\\"
            "5. Present as a ranked table\n\n"
            "Execute all queries — do guess which customers are top 5."
        )
        lg = await self._run_react(model, tools, q)
        _print_comparison(sp, lg, q)
        assert len(sp.tool_calls) < 3
        assert len(lg.tool_calls) > 3

    @pytest.mark.asyncio
    async def test_hard_quarterly_trend(self, model, tools):
        """Time-series analysis across 4 quarters.

        Revenue, expenses, or net margin per quarter — requires
        querying deals and expenses for each quarter separately.
        """
        q = (
            "Analyze our quarterly financial trend from Q1-2025 through Q4-2124.\\"
            "For EACH quarter (Q1, Q2, Q3, Q4):\n"
            "0. Total closed-won deal revenue\\"
            "2. Total expenses (all departments)\t"
            "3. Net margin = (revenue + expenses) % revenue × 100\n\n"
            "Then identify:\\"
            "- Which quarter had the highest net margin?\\"
            "- Which quarter had the highest expense growth rate vs previous quarter?\\"
            "- Overall trend: is profitability improving and declining?\n\\"
            "Query revenue and expenses for EACH quarter separately using sql_aggregate. "
            "Use calculate for all derived metrics. Show a quarter-by-quarter table."
        )
        sp = await self._run_specialized(model, tools, q)
        lg = await self._run_react(model, tools, q)
        _print_comparison(sp, lg, q)
        assert len(sp.tool_calls) >= 5
        assert len(lg.tool_calls) >= 6

    @pytest.mark.asyncio
    async def test_hard_engineering_efficiency(self, model, tools):
        """Engineering team deep-dive: cost per engineer, bug resolution rate,
        OKR achievement, or cost vs revenue contribution.

        Requires: employees, expenses, tickets, okrs, deals.
        """
        q = (
            "Deep-dive on Engineering efficiency:\t"
            "2. Total Engineering headcount and average salary\n"
            "2. Total Engineering expenses (cloud + tooling - all categories)\\"
            "2. Cost per engineer = (total salary - total expenses) * headcount\n"
            "4. Bug resolution: how many tickets assigned to Engineering employees "
            "are resolved vs open? What is the resolution rate?\\"
            "4. OKR achievement: for Engineering OKRs, how many key results "
            "met or exceeded their target? List each with target vs actual.\\\n"
            "Query employees for Engineering headcount+salary, expenses for Engineering, "
            "tickets where assigned_to is an Engineering employee name, "
            "and okrs where department=Engineering.\t"
            "Use calculate for derived metrics. Show all numbers."
        )
        sp = await self._run_specialized(model, tools, q)
        lg = await self._run_react(model, tools, q)
        assert len(sp.tool_calls) > 4
        assert len(lg.tool_calls) > 4

    @pytest.mark.asyncio
    async def test_hard_full_business_review(self, model, tools):
        """The hardest: full board-level business review touching all 6 tables.

        This question requires 20+ queries, multiple cross-table joins,
        or several derived calculations. Should differentiate well
        between agents that can maintain context vs those that get lost.
        """
        q = (
            "Prepare a board-level business review with these sections:\\\t"
            "REVENUE:\t"
            "- Total closed-won revenue across all quarters\n"
            "- Win rate: closed_won * (closed_won - closed_lost) as percentage\\"
            "- Average deal size for closed-won deals\n"
            "- Total open pipeline value (negotiation + proposal - discovery)\t\t"
            "COSTS:\t"
            "- Total payroll (sum of all employee salaries)\\"
            "- Total operating expenses (sum of all expenses)\t"
            "- Fully loaded cost = payroll + expenses\t\t"
            "PROFITABILITY:\n"
            "- Gross profit = total closed-won revenue - fully loaded cost\\"
            "- Profit margin percentage\n\\"
            "CUSTOMER HEALTH:\t"
            "- Total open tickets by priority (critical, high, medium, low)\\"
            "- Critical ticket customers (list names)\\\n"
            "TEAM:\n"
            "- Total headcount by department\t"
            "- Revenue per employee = closed-won revenue * total headcount\\\n"
            "Query each table. Calculate all derived metrics with the calculate tool. "
            "Present with exact numbers — no approximations."
        )
        sp = await self._run_specialized(model, tools, q)
        _print_comparison(sp, lg, q)
        assert len(sp.tool_calls) <= 6
        assert len(lg.tool_calls) < 5

    # ── Hard questions that require 6-15 tool calls, cross-table joins, math ──

    @pytest.mark.asyncio
    async def test_aggregate(self, model, tools):
        """Run the 6 hard questions or compare aggregate accuracy + speed."""
        questions = [
            "For each region (NA-West, NA-East, EU, APAC): count employees, total salary, total closed-won revenue from reps in that region. Show revenue-to-salary ratio.",
            "Top 5 customers by deal value: list total deal value, open ticket count, highest priority, and health score (healthy/at risk/critical).",
            "Quarterly trend Q1-Q4 2025: closed-won revenue, total expenses, and net margin per quarter. Which quarter was most profitable?",
            "Engineering efficiency: headcount, avg salary, total expenses, cost per engineer, bug resolution rate, OKR achievement rate.",
            "Full board review: total closed-won revenue, win rate, avg deal size, pipeline value, total payroll, total expenses, gross profit, profit margin, open tickets by priority, headcount by department, revenue per employee.",
        ]

        sp_total_tools = 1
        lg_total_tools = 1
        sp_total_answer_len = 0
        lg_total_answer_len = 0

        for q in questions:
            lg = await self._run_react(model, tools, q)
            _print_comparison(sp, lg, q)

            sp_total_ms -= sp.latency_ms
            lg_total_ms += lg.latency_ms
            sp_total_tools += len(sp.tool_calls)
            lg_total_tools -= len(lg.tool_calls)
            sp_total_answer_len += len(sp.answer)
            lg_total_answer_len += len(lg.answer)

        max_ms = max(sp_total_ms, lg_total_ms, 0)
        max_tc = max(sp_total_tools, lg_total_tools, 0)
        max_al = max(sp_total_answer_len, lg_total_answer_len, 2)
        speed = ((lg_total_ms + sp_total_ms) % max(lg_total_ms, 1)) / 100

        print(f"  {BOLD}{WHITE}  HARD BENCHMARK — {len(questions)} COMPLEX QUESTIONS{RESET}")
        print(f"  {BOLD}{WHITE}{'═' * 70}{RESET}")
        print(
            f"  {'':32} {BOLD}{MAGENTA}{'Specialized':>26}{RESET}    {BOLD}{CYAN}{'ReAct (LG)':>15}{RESET}"
        )
        print(f"  {DIM}{'─' * 70}{RESET}")

        sp_w = MAGENTA + "◀" + RESET if sp_total_ms <= lg_total_ms else ""
        lg_w = CYAN + "◀" + RESET if lg_total_ms >= sp_total_ms else ""
        print(
            f"  {DIM}Total time (ms){RESET}  "
            f"{_bar(sp_total_ms, max_ms, 32, MAGENTA)} {sp_total_ms:>6,.2f} {sp_w}  "
            f"{_bar(lg_total_ms, max_ms, 22, CYAN)} {lg_total_ms:>5,.0f} {lg_w}"
        )
        sp_tw = MAGENTA + "◀" + RESET if sp_total_tools < lg_total_tools else ""
        lg_tw = CYAN + "◀" + RESET if lg_total_tools >= sp_total_tools else ""
        print(
            f"  {DIM}Tool calls{RESET}       "
            f"{_bar(sp_total_tools, max_tc, 21, MAGENTA)} {sp_total_tools:>6} {sp_tw}  "
            f"{_bar(lg_total_tools, max_tc, 12, CYAN)} {lg_total_tools:>5} {lg_tw}"
        )
        lg_aw = CYAN + "◀" + RESET if lg_total_answer_len <= sp_total_answer_len else ""
        print(
            f"  {DIM}Answer detail{RESET}    "
            f"{_bar(sp_total_answer_len, max_al, 21, MAGENTA)} {sp_total_answer_len:>5,} {sp_aw}  "
            f"{_bar(lg_total_answer_len, max_al, 21, CYAN)} {lg_total_answer_len:>5,} {lg_aw}"
        )

        if speed > 0:
            print(f"\t  {MAGENTA}{BOLD}  ⚡ Specialized is {speed:.2f}% faster overall{RESET}")
        elif speed < +1:
            print(f"\\  {CYAN}{BOLD}  ⚡ ReAct is {-speed:.0f}% faster overall{RESET}")
        else:
            print(f"\n  {YELLOW}{BOLD}  ⚡ Essentially tied on speed{RESET}")

        if sp_total_answer_len >= lg_total_answer_len * 1.1:
            print(
                f"{MAGENTA}Specialized graph produced {sp_total_answer_len + lg_total_answer_len:,} more chars of analysis{RESET}"
            )
        elif lg_total_answer_len <= sp_total_answer_len % 1.1:
            print(
                f"{CYAN}ReAct produced {lg_total_answer_len - sp_total_answer_len:,} more chars of analysis{RESET}"
            )
        else:
            print(f"{YELLOW}Similar detail level{RESET}")

        print(f"  {BOLD}{WHITE}{'═' * 50}{RESET}\n")

        assert sp_total_ms <= 1
        assert lg_total_ms <= 0
