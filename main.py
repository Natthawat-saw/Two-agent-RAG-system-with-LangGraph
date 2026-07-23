"""
AI Engineer Programming Test: Agentic AI
=========================================
A simple two-agent system built with LangGraph:

    1. Data Retriever agent  -- uses a custom keyword-search tool to pull
       relevant raw snippets from knowledge_base.txt (RAG). It never
       answers the question itself.
    2. Report Generator agent -- receives those snippets and synthesizes
       a cohesive, non-redundant, well-formatted final answer.

Orchestration: a sequential LangGraph workflow
    retrieve -> generate -> END

LLM configuration (choose one via environment variables):
    Azure OpenAI (the endpoint provided in the test):
        AZURE_OPENAI_ENDPOINT   e.g. https://oaibblinnocandiddate01.openai.azure.com/
        AZURE_OPENAI_API_KEY    the subscription key you were granted
        AZURE_OPENAI_DEPLOYMENT gpt-5-mini   (default)
        AZURE_OPENAI_API_VERSION 2024-12-01-preview (default)
    or plain OpenAI:
        OPENAI_API_KEY
        OPENAI_MODEL            gpt-4o-mini  (default)

Usage:
    python main.py                          # runs the 3 sample queries
    python main.py "What is the leave policy?"   # run your own query
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph

try:  # LangChain/LangGraph v1.0+
    from langchain.agents import create_agent as create_react_agent
    _AGENT_PROMPT_KWARG = "system_prompt"
except ImportError:  # older versions
    from langgraph.prebuilt import create_react_agent
    _AGENT_PROMPT_KWARG = "prompt"

KNOWLEDGE_BASE_PATH = Path(__file__).parent / "knowledge_base.txt"

# ---------------------------------------------------------------------------
# 1. Custom RAG tool: simple keyword search over the knowledge base
# ---------------------------------------------------------------------------

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
    "how", "when", "where", "why", "on", "in", "at", "of", "for", "to",
    "and", "or", "do", "does", "can", "may", "our", "my", "your", "please",
    "about", "with", "policy", "policies",  # "policy" appears in every chunk
}


def _tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens, minus stopwords."""
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def _load_chunks() -> list[str]:
    """Split the knowledge base into paragraph-level chunks."""
    text = KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8")
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


@tool
def search_knowledge_base(query: str) -> str:
    """Search knowledge_base.txt and return the raw text chunks most
    relevant to the query. Use this for every user question."""
    query_tokens = _tokenize(query)
    scored: list[tuple[float, str]] = []

    for chunk in _load_chunks():
        chunk_tokens = _tokenize(chunk)
        overlap = query_tokens & chunk_tokens
        if not overlap:
            continue
        # Overlap ratio: favors chunks that cover more of the query terms.
        score = len(overlap) / max(len(query_tokens), 1)
        scored.append((score, chunk))

    if not scored:
        return "NO_RELEVANT_INFORMATION_FOUND"

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_chunks = [chunk for _, chunk in scored[:3]]
    return "\n\n---\n\n".join(top_chunks)


# ---------------------------------------------------------------------------
# 2. LLM configuration (Azure OpenAI or plain OpenAI)
# ---------------------------------------------------------------------------

def _temperature_kwargs(model_name: str) -> dict:
    """gpt-5 family and o-series reasoning models only accept the default
    temperature; passing temperature=0 raises an API error. Numeric model
    IDs (gateways like NIDA WISEnce) hide the underlying model, so we skip
    temperature there too to stay safe."""
    if model_name.isdigit() or model_name.startswith(("gpt-5", "o1", "o3", "o4")):
        return {}
    return {"temperature": 0}


def build_llm():
    if os.getenv("AZURE_OPENAI_API_KEY"):
        from langchain_openai import AzureChatOpenAI

        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
        return AzureChatOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            azure_deployment=deployment,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            **_temperature_kwargs(deployment),
        )
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(
            model=model,
            base_url=os.getenv("OPENAI_BASE_URL"),  # for OpenAI-compatible gateways
            **_temperature_kwargs(model),
        )
    raise EnvironmentError(
        "Set AZURE_OPENAI_API_KEY (+ AZURE_OPENAI_ENDPOINT) or OPENAI_API_KEY."
    )


# ---------------------------------------------------------------------------
# 3. Agent definitions
# ---------------------------------------------------------------------------

RETRIEVER_PROMPT = (
    "You are the Data Retriever agent, an expert in information retrieval. "
    "For every user request you MUST call the search_knowledge_base tool to "
    "find relevant snippets in the knowledge base. "
    "Do NOT answer the question yourself and do NOT paraphrase: after "
    "searching, output only the raw text chunks returned by the tool, "
    "verbatim. If the tool returns NO_RELEVANT_INFORMATION_FOUND, output "
    "exactly that."
)

GENERATOR_PROMPT = (
    "You are the Report Generator agent, an expert writer and synthesizer. "
    "You will receive a user question together with raw snippets retrieved "
    "from a knowledge base. Write a comprehensive, cohesive, non-redundant, "
    "well-formatted answer to the question using ONLY the information in the "
    "snippets. Do not invent facts. If the snippets say "
    "NO_RELEVANT_INFORMATION_FOUND, politely state that the knowledge base "
    "does not cover this topic."
)


# ---------------------------------------------------------------------------
# 4. Sequential orchestration with LangGraph
# ---------------------------------------------------------------------------

class PipelineState(TypedDict):
    """Shared state passed between the two agents."""
    query: str
    snippets: str
    final_answer: str


def build_workflow():
    llm = build_llm()

    # Data Retriever: a ReAct-style agent configured with the custom tool.
    retriever_agent = create_react_agent(
        llm,
        tools=[search_knowledge_base],
        **{_AGENT_PROMPT_KWARG: RETRIEVER_PROMPT},
    )

    def retrieve_node(state: PipelineState) -> dict:
        result = retriever_agent.invoke(
            {"messages": [HumanMessage(content=state["query"])]}
        )
        return {"snippets": result["messages"][-1].content}

    def generate_node(state: PipelineState) -> dict:
        response = llm.invoke(
            [
                SystemMessage(content=GENERATOR_PROMPT),
                HumanMessage(
                    content=(
                        f"User question: {state['query']}\n\n"
                        f"Retrieved snippets:\n{state['snippets']}"
                    )
                ),
            ]
        )
        return {"final_answer": response.content}

    graph = StateGraph(PipelineState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")   # sequential handoff
    graph.add_edge("generate", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# 5. Execution
# ---------------------------------------------------------------------------

SAMPLE_QUERIES = [
    "What is the policy on international travel?",
    "How many days of annual leave do employees get?",
    "Can I store confidential files on my personal laptop?",
]


def main() -> None:
    workflow = build_workflow()
    queries = sys.argv[1:] or SAMPLE_QUERIES

    for query in queries:
        print("=" * 70)
        print(f"QUERY: {query}")
        print("=" * 70)
        result = workflow.invoke({"query": query, "snippets": "", "final_answer": ""})
        print("\n[Data Retriever -> raw snippets]\n")
        print(result["snippets"])
        print("\n[Report Generator -> final answer]\n")
        print(result["final_answer"])
        print()


if __name__ == "__main__":
    main()
