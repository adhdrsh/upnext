"""HTTP API around the serving recommender (serve.py).

    GET  /                           the demo page
    GET  /replay?sitting=...         step through a test sitting with all three systems
    GET  /health                     what is loaded: model and report files, blend weight, catalogue size
    GET  /songs?q=...&limit=20       find songs by track or artist, most played first (all songs heard in
                                     training, each marked whether it can be recommended)
    POST /recommend                  {"history": [items], "k": 20, "system": "blend"}; an item is a recording
                                     id, or {"recording_id": ...} and/or {"track": ..., "artist": ...}

Interactive docs at /docs. Run on the real data (needs the `serve` and `models` extras):

    .venv/bin/python -m upnext.api --port 8000                  the open service (default): any of the
                                                                 2.1 million songs heard in training
    .venv/bin/python -m upnext.api --service known --port 8000  the study's 100,000-song service
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from .serve import MAX_HISTORY, Recommender


class HistoryItem(BaseModel):
    recording_id: Optional[str] = Field(None, max_length=100)
    track: Optional[str] = Field(None, max_length=500)
    artist: Optional[str] = Field(None, max_length=500)

    @model_validator(mode="after")
    def something_given(self):
        if not (self.recording_id or self.track):
            raise ValueError("give a recording_id, or a track (with its artist)")
        return self


class RecommendRequest(BaseModel):
    history: List[Union[str, HistoryItem]] = Field(
        ..., max_length=1000, description="oldest first: recording ids (MusicBrainz), or items with a recording_id "
                                          "and/or track and artist")
    k: int = Field(20, ge=1, le=100)
    system: Literal["blend", "markov", "transformer"] = "blend"


class Song(BaseModel):
    recording_id: str
    track: Optional[str]
    artist: Optional[str]
    plays: int = Field(description="plays in the training period")
    recommendable: bool = Field(True, description="a song the systems can recommend")


class Result(Song):
    rank: int
    p_markov: float = Field(description="share of the last song's training followers that were this song")
    p_model: Optional[float] = Field(description="the transformer's probability for this song next")
    seen_pair: Optional[bool] = Field(description="did this song ever follow the last one in training?")


class Given(BaseModel):
    recording_id: Optional[str]
    track: Optional[str]
    artist: Optional[str]


class Heard(BaseModel):
    track: Optional[str]
    artist: Optional[str]


class Resolution(BaseModel):
    given: Given
    rule: Literal["known", "same name", "artist only", "unknown"]
    used: bool
    note: Optional[str]
    song: Optional[Song] = Field(description="the song used for this item")
    heard_as: Optional[Heard] = Field(description="for a recording id the systems do not use as itself: its usual name")


class RecommendResponse(BaseModel):
    system: str
    k: int
    used: int = Field(description="songs of the history that were used")
    dropped: List[str] = Field(description="items skipped (recording id, or track - artist); see resolution")
    ignored_as_too_old: int = Field(description=f"usable songs before the last {MAX_HISTORY}, not used")
    fallback: Optional[str]
    last_song: Optional[Song]
    results: List[Result]
    resolution: List[Resolution] = Field(description="what was done with each history item, in order")


def create_app(rec) -> FastAPI:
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
        if hasattr(rec, "health"):  # the open service
            sizes = rec.health()
        else:
            sizes = {"songs": len(rec.catalogue), "service": "known: the study's 100,000 songs",
                     "searchable_songs": rec.resolver.size() if rec.resolver else len(rec.catalogue)}
        return {"status": "ok", "systems": ["blend", "markov", "transformer"], "blend_weight": rec.weight, **sizes,
                "max_history": MAX_HISTORY, "files": getattr(rec, "files", {}),
                "start_seconds": getattr(rec, "start_seconds", None)}

    @app.get("/songs", response_model=List[Song])
    def songs(q: str = Query(..., min_length=1, max_length=200), limit: int = Query(20, ge=1, le=100)):
        return rec.search(q, limit)

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest):
        try:
            history = [h if isinstance(h, str) else h.model_dump() for h in req.history]
            return rec.recommend(history, req.k, req.system)
        except ValueError as e:  # the request model checks the same things; kept for safety
            raise HTTPException(status_code=422, detail=str(e))

    return app


def main() -> None:
    import torch
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service", choices=("open", "known"), default="open",
                    help="open: every song heard in training (all-songs plan step 10); known: the 100,000 songs")
    ap.add_argument("--open-model", type=Path, default=Path("data/processed/models/sasrec_425k.pt"))
    ap.add_argument("--markov", type=Path, default=Path("data/processed/markov_open"))
    ap.add_argument("--hybrid", type=Path, default=Path("data/processed/hybrid"))
    ap.add_argument("--open-sessions", type=Path, default=Path("data/processed/sessions_open"))
    ap.add_argument("--weight-report", type=Path, default=Path("reports/open_hybrid_val.json"))
    ap.add_argument("--sessions", type=Path, default=Path("data/processed/sessions"))
    ap.add_argument("--model", type=Path, default=Path("data/processed/models/sasrec_128.pt"))
    ap.add_argument("--blend-report", type=Path, default=Path("reports/blend_sasrec.json"))
    ap.add_argument("--catalogue", type=Path, default=Path("data/processed/catalogue.parquet"))
    ap.add_argument("--names", type=Path, default=Path("data/processed/names"),
                    help="name index from names.py (all songs heard in training); 'none' to accept known ids only")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    names = None if str(args.names).lower() == "none" else args.names
    if args.service == "open":
        if names is None:
            raise SystemExit("the open service needs the name index (--names)")
        from .serve_open import OpenRecommender

        rec = OpenRecommender.from_files(args.open_model, args.markov, args.hybrid, names, args.open_sessions,
                                         args.weight_report)
    else:
        rec = Recommender.from_files(args.sessions, args.model, args.blend_report, args.catalogue, names_dir=names)
    rec.start_seconds = round(time.time() - started, 1)
    print(f"loaded in {rec.start_seconds} s", flush=True)
    uvicorn.run(create_app(rec), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
