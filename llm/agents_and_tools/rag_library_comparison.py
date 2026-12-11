"""Optional public library comparison; not needed by the core notebooks."""

from importlib.metadata import version
from typing import List, TypedDict

from rag_drills import DOCUMENTS, retrieve_or_abstain, split_headings


class State(TypedDict, total=False):
    query: str
    status: str
    evidence_ids: List[str]


def main():
    from langchain_text_splitters import MarkdownHeaderTextSplitter
    from langgraph.graph import END, START, StateGraph

    chunks = split_headings(DOCUMENTS)
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "section")],
                                          strip_headers=False)
    reference = splitter.split_text(DOCUMENTS)
    assert [doc.metadata["section"] for doc in reference] == [c.title for c in chunks]

    def read(state: State):
        return retrieve_or_abstain(state["query"], chunks)

    def route(state: State):
        return "cite" if state["evidence_ids"] else "abstain"

    def finish(state: State):
        return {"status": state["status"]}

    graph = StateGraph(State)
    graph.add_node("retrieve", read)
    graph.add_node("cite", finish)
    graph.add_node("abstain", finish)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route, {"cite": "cite", "abstain": "abstain"})
    graph.add_edge("cite", END)
    graph.add_edge("abstain", END)
    run = graph.compile()
    for query in ("camera loans", "banana"):
        expected = retrieve_or_abstain(query, chunks)
        assert run.invoke({"query": query}) == {"query": query, **expected}
    print("Comparison passed:", version("langgraph"), version("langchain-text-splitters"))


if __name__ == "__main__":
    main()
