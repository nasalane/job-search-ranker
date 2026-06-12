"""FastAPI service exposing search, recommend and explain endpoints.

Run with:  PYTHONPATH=src uvicorn jobrec.serve.api:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import service


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.get_system()  # build + cache the system once, before serving
    yield


app = FastAPI(title="Explainable Job Recommender", lifespan=lifespan,
              description="Hybrid retrieval + LambdaMART ranking with SHAP explanations.")


class SearchRequest(BaseModel):
    query: str = Field(..., examples=["senior data engineer aws spark"])
    k: int = 10


class RecommendRequest(BaseModel):
    skills: list[str] = Field(..., examples=[["python", "sql", "spark", "aws"]])
    desired_role: str = ""
    location: str = ""
    remote: bool | None = None
    seniority: int = 2
    min_salary: float | None = None
    k: int = 10


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest):
    return {"query": req.query, "results": service.search(req.query, req.k)}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    return {"results": service.recommend(
        skills=req.skills, desired_role=req.desired_role, location=req.location,
        remote=req.remote, seniority=req.seniority, min_salary=req.min_salary, k=req.k)}
