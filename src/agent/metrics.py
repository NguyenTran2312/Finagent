"""Map paraphrased subquery metrics to metric-tree node ids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from src.agent.llm import StructuredLlm
from src.calculation.metric_tree import MetricTree, Template
from src.extraction.templates import TickerTemplates
from src.query_paraphrase.schemas import QueryPlan
from src.semantic import SemanticLayer

@dataclass(frozen=True)
class MetricMapping:
    subquery_id: str
    node_id: str | None
    how: Literal["catalog", "alias", "llm", "inapplicable", "unmapped"]


class MetricChoice(BaseModel):
    subquery_id: str
    node_id: str | None = None


class MetricChoices(BaseModel):
    choices: list[MetricChoice]


def _template_for(templates: TickerTemplates, ticker: str | None) -> Template:
    found = templates.get(ticker) if ticker else None
    return found if found in ("corporate", "bank") else "corporate"


def _node_listing(tree: MetricTree, template: Template) -> list[str]:
    lines = [f"{leaf.id} — {leaf.label_vi}" for leaf in tree.leaves(template)]
    lines += [f"{n.id} — {n.label_vi}" for n in tree._derived.values() if template in n.templates]
    return lines


def _prompt(tree: MetricTree, pending: list[tuple]) -> str:
    out = ["Map each subquery to one metric node id, or null.",
           "Reply as choices: subquery_id plus node_id (an id listed for its template).",
           "Quy tắc khớp chính xác: chỉ chọn một node khi nó là đúng cùng một khoản mục/chỉ tiêu "
           "với nội dung truy vấn con. Nếu nội dung là thành phần, dòng con, phần chi tiết hoặc "
           "thuyết minh của một node (hoặc rộng hơn mọi node), trả null cho node_id, "
           "không chọn node cha. Ví dụ: \"Lãi tiền gửi\" chỉ là một khoản trong "
           "doanh thu hoạt động tài chính, không phải toàn bộ financial_income, nên trả null."]
    for template in ("corporate", "bank"):
        if any(t == template for _, t in pending):
            out.append(f"\nNodes for template {template} (node_id — label_vi):")
            out += _node_listing(tree, template)
    out.append("\nSubqueries:")
    for sq, template in pending:
        out.append(f"- {sq.id} [{template}]: {sq.metric_text or sq.metric or sq.question}")
    return "\n".join(out)


def map_metrics(plan: QueryPlan, semantic: SemanticLayer,
                llm: StructuredLlm) -> tuple[tuple[MetricMapping, ...], MetricTree]:
    tree = semantic.tree
    results: dict[str, MetricMapping] = {}
    pending: list[tuple] = []  # (subquery, template): unrecognized by id and by text
    for sq in plan.subqueries:
        template = _template_for(semantic.templates, sq.ticker)
        decided = None
        if sq.metric:
            match = semantic.resolve_id(sq.metric, template)
            if match.status == "matched":
                decided = MetricMapping(sq.id, match.node_id, "catalog")
            elif match.status == "inapplicable":
                decided = MetricMapping(sq.id, None, "inapplicable")
        if decided is None and sq.metric_text:
            match = semantic.resolve_metric(sq.metric_text, template)
            if match.status == "matched":
                decided = MetricMapping(sq.id, match.node_id, "alias")
            elif match.status == "inapplicable":
                decided = MetricMapping(sq.id, None, "inapplicable")
        if decided is not None:
            results[sq.id] = decided
        else:
            pending.append((sq, template))

    if pending:
        reply = llm(_prompt(tree, pending), MetricChoices)
        choices = {c.subquery_id: c for c in reply.choices}
        for sq, template in pending:
            choice = choices.get(sq.id)
            mapping = MetricMapping(sq.id, None, "unmapped")
            if choice is not None and choice.node_id is not None and tree.applies(choice.node_id, template):
                mapping = MetricMapping(sq.id, choice.node_id, "llm")
            results[sq.id] = mapping
    return tuple(results[sq.id] for sq in plan.subqueries), tree
