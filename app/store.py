from typing import Protocol, List
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

class DocumentStore(Protocol):
    def add(self, doc_id: int, text: str, vector: List[float]) -> None: ...
    def search(self, question: str, query_vector: List[float], limit: int) -> List[str]: ...
    def is_qdrant(self) -> bool: ...
    def memory_count(self) -> int: ...

class InMemoryDocumentStore:
    def __init__(self):
        self._docs: List[str] = []

    def add(self, doc_id: int, text: str, vector: List[float]) -> None:
        self._docs.append(text)

    def search(self, question: str, query_vector: List[float], limit: int) -> List[str]:
        # preserve existing behavior: substring match, else fallback first doc
        results = [d for d in self._docs if question.lower() in d.lower()]
        if not results and self._docs:
            results = [self._docs[0]]
        return results

    def is_qdrant(self) -> bool:
        return False

    def memory_count(self) -> int:
        return len(self._docs)

class QdrantDocumentStore:
    def __init__(self, url: str, collection: str, vector_size: int):
        self.collection = collection
        self.client = QdrantClient(url)

        # preserve existing behavior: recreate collection on startup
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )

    def add(self, doc_id: int, text: str, vector: List[float]) -> None:
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=doc_id, vector=vector, payload={"text": text})]
        )

    def search(self, question: str, query_vector: List[float], limit: int) -> List[str]:
        hits = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=limit
        )
        return [h.payload["text"] for h in hits]

    def is_qdrant(self) -> bool:
        return True

    def memory_count(self) -> int:
        # preserve old /status behavior: memory count is 0 when using qdrant
        return 0

def build_store(vector_size: int, url: str, collection: str) -> DocumentStore:
    try:
        return QdrantDocumentStore(url, collection, vector_size)
    except Exception:
        print("⚠️  Qdrant not available. Falling back to in-memory list.")
        return InMemoryDocumentStore()