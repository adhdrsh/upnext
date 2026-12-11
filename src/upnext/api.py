"""HTTP API around the serving recommender (serve.py).

    GET  /                           the demo page
    GET  /replay?sitting=...         step through a test sitting with all three systems
    GET  /health                     what is loaded: model and report files, blend weight, catalogue size
    GET  /songs?q=...&limit=20       find songs by track or artist, most played first
    POST /recommend                  {"history": [recording ids], "k": 20, "system": "blend"}

Interactive docs at /docs. Run on the real data (needs the `serve` and `models` extras):

    .venv/bin/python -m upnext.api --port 8000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .serve import MAX_HISTORY, Recommender


class RecommendRequest(BaseModel):
    history: List[str] = Field(..., max_length=1000, description="recording ids (MusicBrainz), oldest first")
    k: int = Field(20, ge=1, le=100)
    system: Literal["blend", "markov", "transformer"] = "blend"


class Song(BaseModel):
    recording_id: str
    track: Optional[str]
    artist: Optional[str]
    plays: int = Field(description="plays in the training period")


class Result(Song):
    rank: int
    p_markov: float = Field(description="share of the last song's training followers that were this song")
    p_model: Optional[float] = Field(description="the transformer's probability for this song next")
    seen_pair: Optional[bool] = Field(description="did this song ever follow the last one in training?")


class RecommendResponse(BaseModel):
    system: str
    k: int
    used: int = Field(description="songs of the history that were used")
    dropped: List[str] = Field(description="recording ids not in the catalogue, skipped")
    ignored_as_too_old: int = Field(description=f"known songs before the last {MAX_HISTORY}, not used")
    fallback: Optional[str]
    last_song: Optional[Song]
    results: List[Result]


def create_app(rec: Recommender) -> FastAPI:
    app = FastAPI(title="upnext", version="0.1.0",
                  description="Next-song recommendations from the study's frozen models (ListenBrainz, CC0).")

    page = (Path(__file__).parent / "static" / "demo.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo():
        return page

    @app.get("/replay")
    def replay(sitting: Optional[int] = Query(None, ge=0), seed: Optional[int] = None):
        try:
            return rec.replay(sitting, seed=seed)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "systems": ["blend", "markov", "transformer"], "blend_weight": rec.weight,
                "songs": len(rec.catalogue), "max_history": MAX_HISTORY, "files": getattr(rec, "files", {}),
                "start_seconds": getattr(rec, "start_seconds", None)}

    @app.get("/songs", response_model=List[Song])
    def songs(q: str = Query(..., min_length=1, max_length=200), limit: int = Query(20, ge=1, le=100)):
        return rec.search(q, limit)

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest):
        try:
            return rec.recommend(req.history, req.k, req.system)
        except ValueError as e:  # the request model checks the same things; kept for safety
            raise HTTPException(status_code=422, detail=str(e))

    return app


def main() -> None:
    import torch
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, default=Path("data/processed/sessions"))
    ap.add_argument("--model", type=Path, default=Path("data/processed/models/sasrec_128.pt"))
    ap.add_argument("--blend-report", type=Path, default=Path("reports/blend_sasrec.json"))
    ap.add_argument("--catalogue", type=Path, default=Path("data/processed/catalogue.parquet"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    rec = Recommender.from_files(args.sessions, args.model, args.blend_report, args.catalogue)
    rec.start_seconds = round(time.time() - started, 1)
    print(f"loaded in {rec.start_seconds} s", flush=True)
    uvicorn.run(create_app(rec), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
