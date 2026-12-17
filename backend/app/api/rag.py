from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.engine import (
    RAGConfigurationError,
    answer_question,
    index_file,
)

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    file_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/index/{file_id}")
def index_uploaded_file(file_id: str):
    try:
        return index_file(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RAGConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@router.post("/ask")
def ask_documents(request: AskRequest):
    try:
        return answer_question(
            request.question,
            file_id=request.file_id,
            top_k=request.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RAGConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc
