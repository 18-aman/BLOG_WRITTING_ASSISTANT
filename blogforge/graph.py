"""The LangGraph pipeline.

Router -> (Research) -> Planner -> parallel Writers -> Reducer subgraph:
    merge_content -> edit_post -> verify_facts -> validate_citations
    -> plan_visuals -> build_and_place_visuals
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from blogforge.agents.checks import validate_citations, verify_facts
from blogforge.agents.editor import edit_post, merge_content
from blogforge.agents.planner import fanout, orchestrator_node
from blogforge.agents.research import research_node
from blogforge.agents.router import route_next, router_node
from blogforge.agents.visuals import build_and_place_visuals, plan_visuals
from blogforge.agents.writer import worker_node
from blogforge.schemas import State


# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("edit_post", edit_post)
reducer_graph.add_node("verify_facts", verify_facts)
reducer_graph.add_node("validate_citations", validate_citations)
reducer_graph.add_node("plan_visuals", plan_visuals)
reducer_graph.add_node("build_and_place_visuals", build_and_place_visuals)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "edit_post")
reducer_graph.add_edge("edit_post", "verify_facts")
reducer_graph.add_edge("verify_facts", "validate_citations")
reducer_graph.add_edge("validate_citations", "plan_visuals")
reducer_graph.add_edge("plan_visuals", "build_and_place_visuals")
reducer_graph.add_edge("build_and_place_visuals", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
