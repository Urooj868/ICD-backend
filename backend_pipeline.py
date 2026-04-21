import os
import logging
from contextlib import asynccontextmanager
from typing import Literal

import faiss
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
EXCEL_PATH      = os.path.join(os.path.dirname(__file__), "ICD_10_Diagnostic_Codes_mapp.xlsx")
MODEL_NAME      = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K   = 5
ANOMALY_THRESH  = 0.45
LOW_CONF_THRESH = 0.60

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("icd-api")

_state: dict = {}

def _build_description(row: pd.Series) -> str:
    return (
        f"Description: {row['SHORT DESCRIPTION (VALID ICD-10 FY2025)']} "
        f"Gender: {row['GENDER']} "
        f"Age: {row['AGE']}"
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading ICD-10 data …")
    if not os.path.exists(EXCEL_PATH):
        log.error(f"Excel file not found at {EXCEL_PATH}")
        yield
        return

    df = pd.read_excel(EXCEL_PATH)
    # Strip whitespace from columns to prevent KeyError
    df.columns = df.columns.str.strip()
    
    required_cols = ["CODE", "SHORT DESCRIPTION (VALID ICD-10 FY2025)", "GENDER", "AGE"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        log.error(f"Missing columns in Excel: {missing}")
        yield
        return

    df = df[required_cols]
    df["DESCRIPTION"] = df.apply(_build_description, axis=1)
    df.reset_index(drop=True, inplace=True)

    log.info("Loading embedding model …")
    model = SentenceTransformer(MODEL_NAME)

    log.info("Building FAISS index …")
    descriptions = df["DESCRIPTION"].tolist()
    embeddings = model.encode(descriptions, batch_size=256, show_progress_bar=False,
                               normalize_embeddings=True)
    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    _state["df"] = df
    _state["model"] = model
    _state["index"] = index
    _state["embeddings"] = embeddings

    log.info(f"Ready — {len(df):,} ICD-10 codes indexed.")
    yield
    _state.clear()

app = FastAPI(
    title="ICD-10 Semantic Search API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # For Render, we allow all origins or specifically your Vercel URL
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchRequest(BaseModel):
    description: str = Field(..., min_length=3)
    gender: Literal["Any", "Male", "Female", "Context Dependent"] = "Any"
    age: str = "Any"
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)

class ICDResult(BaseModel):
    code: str
    short_description: str
    gender: str
    age: str
    similarity_score: float
    confidence_pct: float

class AnomalyFlag(BaseModel):
    is_anomaly: bool
    reason: str | None = None

class SearchResponse(BaseModel):
    query_string: str
    results: list[ICDResult]
    anomaly: AnomalyFlag
    low_confidence: bool

def _build_query(description: str, gender: str, age: str) -> str:
    return f"Description: {description} Gender: {gender} Age: {age}"

def _detect_anomaly(q_emb: np.ndarray, top_score: float) -> AnomalyFlag:
    if top_score < ANOMALY_THRESH:
        return AnomalyFlag(
            is_anomaly=True,
            reason=f"Match not found. Score {top_score:.3f} below threshold.",
        )
    return AnomalyFlag(is_anomaly=False)

@app.get("/health")
def health():
    return {"status": "ok", "indexed_codes": len(_state.get("df", []))}

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not _state:
        raise HTTPException(503, "Server initialization failed or still in progress.")

    df: pd.DataFrame = _state["df"]
    model: SentenceTransformer = _state["model"]
    index: faiss.Index = _state["index"]

    query_str = _build_query(req.description, req.gender, req.age)
    q_emb = model.encode([query_str], normalize_embeddings=True).astype("float32")

    scores, indices = index.search(q_emb, req.top_k)
    scores, indices = scores[0], indices[0]

    top_score = float(scores[0]) if len(scores) else 0.0

    results = []
    for score, idx in zip(scores, indices):
        row = df.iloc[idx]
        results.append(ICDResult(
            code=row["CODE"],
            short_description=row["SHORT DESCRIPTION (VALID ICD-10 FY2025)"],
            gender=row["GENDER"],
            age=row["AGE"],
            similarity_score=round(float(score), 4),
            confidence_pct=round(float(score) * 100, 1),
        ))

    anomaly = _detect_anomaly(q_emb, top_score)
    low_conf = (not anomaly.is_anomaly) and (top_score < LOW_CONF_THRESH)

    return SearchResponse(
        query_string=query_str,
        results=results,
        anomaly=anomaly,
        low_confidence=low_conf,
    )

@app.get("/age-options")
def age_options():
    df = _state.get("df")
    if df is None:
        return {"options": []}
    return {"options": sorted(df["AGE"].dropna().unique().tolist())}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend_pipeline:app", host="0.0.0.0", port=8000, reload=True)