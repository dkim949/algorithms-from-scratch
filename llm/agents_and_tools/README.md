# Agents and tools

Build with a model. These drills are small and offline: the corpus is a fictional library and astronomy club, and all vectors and graph links are toy data. No model calls, accounts, API keys, or downloads are required for the core route.

## Hands-on retrieval track (2026-12-11)

| Order | Drill | Outcome |
|---|---|---|
| 1 | [Chunking basics](00_chunking_basics.ipynb) | Keep section boundaries and provenance. |
| 2 | [Retrieval and bounded workflow](01_retrieval_and_workflow.ipynb) | Search, cite evidence IDs, or abstain. |
| 3 | [Embedding space and cosine similarity](02_embedding_space.ipynb) | Compare word overlap and vector similarity. |
| 4 | [Hybrid retrieval and reranking](03_hybrid_and_reranking.ipynb) | Fuse rankings and rerank a fixed candidate pool. |
| 5 | [LightRAG and GraphRAG concepts](04_lightrag_and_graphrag.ipynb) | Compare entity and thematic retrieval with citations. |
| 6 | [Agentic RAG and evaluation](05_agentic_rag_and_eval.ipynb) | Run a bounded fallback and score positive and negative cases. |

Start with **00** if Markdown splitting is new, **02** if you already know chunking, or **04** to compare graph-based systems. For each notebook, predict first, run the worked example, fill the faded cell, then try Generate before opening the reference module. The TODOs are intentional and don't execute as part of the worked examples. Numbers use a tiny hand-authored corpus and aren't benchmark results.

Core: Python 3.11+ standard library. In Jupyter or VS Code, choose a Python kernel and run the notebooks from this directory. The checked reference is [rag_drills.py](rag_drills.py). From the repository root, run `python3.11 -m unittest discover -s tests -p test_rag_drills.py`.

### Optional framework comparison

The [optional script](rag_library_comparison.py) compares the heading split against LangChain and the bounded workflow against LangGraph. Use a separate Python 3.11+ environment, not the legacy root dependencies. Reference releases as of 2026-12-11: `langchain-text-splitters==1.2.0`, `langgraph==1.3.2`. Install those only for this comparison and run `python llm/agents_and_tools/rag_library_comparison.py` from the repository root; the script prints actual runtime versions. See the [LangChain splitter docs](https://docs.langchain.com/oss/python/langchain/knowledge-base) and [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api). This optional integration is separate from the offline tests.

### Where to go next

- **Late interaction:** [ColBERT](https://github.com/stanford-futuredata/ColBERT) keeps token-level vectors, instead of using one vector per chunk. Next drill: implement MaxSim on tiny vectors and compare with a single-vector ranker.
- **Graph families:** [LightRAG](https://github.com/HKUDS/LightRAG) uses entity and relationship extraction with retrieval at two levels; [Microsoft GraphRAG](https://microsoft.github.io/graphrag/) can answer corpus-level questions using community reports. Lesson 04 only illustrates retrieval scopes with hand-authored links. It doesn't run either implementation. Give both the same flat-retrieval baseline and account for indexing cost and citation fidelity.
- **Adaptive retrieval:** [Self-RAG](https://selfrag.github.io/) is a trained generation-and-reflection system. Lesson 05 is a predictable routing baseline, not Self-RAG. Next, inject a wrong route and compare abstention and evidence citation before adding any model.
- **Evaluation:** Compare retrieval recall/MRR and answer support separately. Include unanswerable and contradictory queries. See [LLM eval](../../statistics_and_eval/llm_eval/README.md).

## Other planned exercises

| Topic | Status | Idea |
|---|---|---|
| Tool-result loop | planned | Call a tool, append the result, and stop when the model answers. |
| MCP | planned | Talk to one tool server and record the protocol version. |
| Agent loop | planned | Generalize the bounded retrieval exercise to multiple tools. |
| Eval harness | planned | Score a fixed set of items and record the grader version. |
