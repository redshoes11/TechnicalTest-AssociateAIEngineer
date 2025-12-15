import time
import json
from itertools import count
from fastapi import FastAPI, HTTPException, Depends, Request

from .models import QuestionRequest, DocumentRequest
from .store import build_store, DocumentStore
from .rag import EmbeddingService, RagWorkflow

VECTOR_SIZE = 128
TOP_K = 2
COLLECTION_NAME = "demo_collection"
QDRANT_URL = "http://localhost:6333"

def create_app() -> FastAPI:
    app = FastAPI(title="Learning RAG Demo")

    store = build_store(vector_size=VECTOR_SIZE, url=QDRANT_URL, collection=COLLECTION_NAME)
    embedder = EmbeddingService(dim=VECTOR_SIZE)
    workflow = RagWorkflow(store=store, embedder=embedder, top_k=TOP_K)
    id_counter = count(start=0)

    app.state.store = store
    app.state.embedder = embedder
    app.state.workflow = workflow
    app.state.id_counter = id_counter

    return app

app = create_app()

def get_store(request: Request) -> DocumentStore:
    return request.app.state.store

def get_embedder(request: Request) -> EmbeddingService:
    return request.app.state.embedder

def get_workflow(request: Request) -> RagWorkflow:
    return request.app.state.workflow

def get_id_counter(request: Request):
    return request.app.state.id_counter


@app.post("/ask")
def ask_question(req: QuestionRequest, workflow: RagWorkflow = Depends(get_workflow)):
    start = time.time()
    try:
        result = workflow.ask(req.question)
        return {
            "question": req.question,
            "answer": result["answer"],
            "context_used": result.get("context", []),
            "latency_sec": round(time.time() - start, 3),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/add")
def add_document(
    req: DocumentRequest,
    store: DocumentStore = Depends(get_store),
    embedder: EmbeddingService = Depends(get_embedder),
    id_counter=Depends(get_id_counter),
):
    try:
        vec = embedder.embed(req.text)
        doc_id = next(id_counter)
        store.add(doc_id, req.text, vec)
        return {"id": doc_id, "status": "added"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status")
def status(
    store: DocumentStore = Depends(get_store),
    workflow: RagWorkflow = Depends(get_workflow),
):
    return {
        "qdrant_ready": store.is_qdrant(),
        "in_memory_docs_count": store.memory_count(),
        "graph_ready": workflow.chain is not None,
    }