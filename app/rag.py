import random
from typing import List
from langgraph.graph import StateGraph, END

from .store import DocumentStore


class EmbeddingService:
    """
    Preserve the original seeding logic (abs(hash(text)) % 10000),
    but avoid touching global RNG state by using a local Random().
    """
    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        seed = abs(hash(text)) % 10000
        rng = random.Random(seed)
        return [rng.random() for _ in range(self.dim)]


class RagWorkflow:
    def __init__(self, store: DocumentStore, embedder: EmbeddingService, top_k: int = 2) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.chain = self._build_graph()

    def _build_graph(self):
        g = StateGraph(dict)
        g.add_node("retrieve", self._retrieve)
        g.add_node("answer", self._answer)
        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "answer")
        g.add_edge("answer", END)
        return g.compile()

    def _retrieve(self, state: dict):
        question = state["question"]
        emb = self.embedder.embed(question)
        state["context"] = self.store.search(question, emb, limit=self.top_k)
        return state

    def _answer(self, state: dict):
        ctx = state.get("context", [])
        state["answer"] = f"I found this: '{ctx[0][:100]}...'" if ctx else "Sorry, I don't know."
        return state

    def ask(self, question: str) -> dict:
        return self.chain.invoke({"question": question})