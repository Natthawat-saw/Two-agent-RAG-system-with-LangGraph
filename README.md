# Agentic AI Test — Two-Agent RAG System (LangGraph)

A simple multi-agent system that answers questions from a local knowledge base using Retrieval-Augmented Generation.

## Architecture

```
User query
   │
   ▼
┌─────────────────────┐   raw snippets   ┌─────────────────────┐
│  Data Retriever      │ ───────────────▶ │  Report Generator    │ ──▶ final answer
│  (ReAct agent +      │                  │  (LLM synthesizer,   │
│   custom search tool)│                  │   no tools)          │
└─────────────────────┘                  └─────────────────────┘
        LangGraph sequential workflow: retrieve → generate → END
```

- **Data Retriever** — a `create_react_agent` configured with one custom tool, `search_knowledge_base`, which reads `knowledge_base.txt`, splits it into paragraph chunks, and ranks chunks by keyword-overlap score with the query (stopwords removed, top-3 returned). The agent is instructed to output only raw verbatim chunks — it never answers the question itself.
- **Report Generator** — a plain LLM call with a synthesizer system prompt. It receives the user question plus the raw snippets and produces a cohesive, non-redundant, well-formatted answer grounded only in the snippets. If retrieval found nothing, it says so instead of hallucinating.
- **Orchestration** — a LangGraph `StateGraph` with shared state `{query, snippets, final_answer}` and a fixed sequential edge `retrieve → generate`, satisfying the "Data Retriever output passed as input to Report Generator" requirement.

## Setup

```bash
pip install -r requirements.txt
```

Configure the LLM with environment variables. The submitted results were produced with **`gpt-5.4-mini` via the NIDA WISEnce gateway** (OpenAI-compatible API):

```cmd
:: Windows (cmd)
set OPENAI_API_KEY=<your key>
set OPENAI_BASE_URL=https://gen.ai.kku.ac.th/nidaacth/api/v1
set OPENAI_MODEL=gpt-5.4-mini
```

The code also supports, with no changes, either the Azure OpenAI endpoint provided in the test:

```bash
export AZURE_OPENAI_ENDPOINT="https://oaibblinnocandiddate01.openai.azure.com/"
export AZURE_OPENAI_API_KEY="<your subscription key>"
export AZURE_OPENAI_DEPLOYMENT="gpt-5-mini"
```

or a standard OpenAI key:

```bash
export OPENAI_API_KEY="sk-..."
```

No API keys are stored in the code — everything is read from environment variables.

## Run

```bash
python main.py                                   # runs 3 built-in sample queries
python main.py "What is the policy on international travel?"
```

Each run prints both stages — the raw snippets from the Data Retriever and the synthesized final answer from the Report Generator — so the screenshot requirement can be captured directly from the terminal.

## Files

| File | Purpose |
|---|---|
| `main.py` | Agents, custom RAG tool, LangGraph orchestration, CLI runner |
| `knowledge_base.txt` | Sample knowledge base (company policies, incl. international travel) |
| `requirements.txt` | Dependencies |
