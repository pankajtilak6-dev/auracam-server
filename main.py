"""
main.py — FastAPI server for the AuraCam mobile app.

Provides:
  • GET  /health              – server health check
  • GET  /poses               – list all pose IDs and generation status
  • GET  /wireframe/{id}      – serve a wireframe PNG overlay
  • GET  /image/{id}          – serve the original aesthetic image
  • GET  /search_poses        – search for poses by keyword
  • GET  /search_wireframe/{id} – wireframe for a searched pose
  • WS   /ws                  – real-time pose coaching + scene-aware pose updates

Scene-aware flow (WebSocket):
  1. Phone sends binary JPEG frames.
  2. Server runs Gemini coaching tip  (every 5 s) → {"type": "coaching", "message": "..."}
  3. Server runs Gemini scene analysis (every 10 s):
       - Detects scene ("beach"), people count ("couple"), vibe ("romantic")
       - Builds query "couple beach poses aesthetic"
       - Downloads + wireframes matching images via PoseSearcher
       - Pushes {"type": "poses_update", "poses": [...]} back to client
  4. Flutter carousel replaces itself with the context-matched poses.

Run with:
    python main.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from gemini_coach import GeminiCoach
from wireframe_generator import POSE_DATABASE, WireframeGenerator
from pose_search import PoseSearcher, SearchedPose

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("auracam")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
# Render and Railway inject 'PORT'; fall back to SERVER_PORT then 8765
SERVER_PORT: int = int(os.getenv("PORT") or os.getenv("SERVER_PORT", "8765"))

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
wireframe_gen: WireframeGenerator | None = None
gemini_coach: GeminiCoach | None = None
wireframes_ready: bool = False
pose_searcher: PoseSearcher | None = None

# Cache of search results keyed by query string.
_search_cache: dict[str, list[SearchedPose]] = {}

# Track which scene query each connected WebSocket last received so we don't
# spam identical pose lists on every frame.
_ws_last_query: dict[int, str] = {}  # id(ws) → last query string


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def _build_scene_query(ctx: dict) -> str:
    """Turn a Gemini scene context dict into a Bing image search query."""
    people  = ctx.get("people", "solo").lower()
    scene   = ctx.get("scene",  "outdoor").lower()
    vibe    = ctx.get("vibe",   "aesthetic").lower()

    # Normalise people count
    if people not in ("solo", "couple", "group"):
        people = "solo"

    query = f"{people} {scene} poses {vibe} photography"
    return query


def _poses_payload(results: list[SearchedPose], server_ip: str) -> list[dict]:
    """Convert SearchedPose list to the JSON payload expected by Flutter."""
    out = []
    for p in results:
        # Determine category from id slug
        cat = "solo"
        if "couple" in p.id:
            cat = "couple"
        elif "group" in p.id:
            cat = "group"
        out.append({
            "id":         p.id,
            "name":       p.name,
            "category":   cat,
            "image_url":  f"http://{server_ip}:{SERVER_PORT}/image/{p.id}",
            "wireframe_url": f"http://{server_ip}:{SERVER_PORT}/wireframe/{p.id}",
        })
    return out


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global wireframe_gen, gemini_coach, pose_searcher

    cache_dir = Path(__file__).resolve().parent / "wireframe_cache"
    wireframe_gen = WireframeGenerator(cache_dir=cache_dir)

    search_cache_dir = Path(__file__).resolve().parent / "search_cache"
    pose_searcher = PoseSearcher(
        search_cache_dir=search_cache_dir,
        wireframe_generator=wireframe_gen,
    )

    if GEMINI_API_KEY and GEMINI_API_KEY != "your_api_key_here":
        gemini_coach = GeminiCoach(api_key=GEMINI_API_KEY)
        logger.info("Gemini Coach enabled (coaching + scene analysis)")
    else:
        logger.warning(
            "⚠️  GEMINI_API_KEY not set — coaching and scene analysis disabled. "
            "Get a free key at https://aistudio.google.com"
        )

    local_ip = get_local_ip()
    print()
    print("=" * 60)
    print("  🎯  AuraCam AI Server is running!")
    print(f"  📡  Local address:  http://{local_ip}:{SERVER_PORT}")
    print(f"  🔌  WebSocket:      ws://{local_ip}:{SERVER_PORT}/ws")
    print()
    print("  Enter the IP address above in the AuraCam app settings.")
    print("=" * 60)
    print()

    yield

    logger.info("Server shutting down …")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="AuraCam AI Server", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "poses_loaded": len(POSE_DATABASE)}


@app.get("/poses")
async def list_poses():
    """Return every pose that has been loaded so far (dynamic, scene-seeded)."""
    poses = []
    for pose in POSE_DATABASE:
        poses.append({
            "id":        pose["id"],
            "name":      pose["name"],
            "category":  pose.get("category", "solo"),
            "image_url": pose.get("image_url", ""),
            "ready":     wireframe_gen.get_wireframe_path(pose["id"]) is not None
                         if wireframe_gen else False,
        })
    return {"poses": poses}


@app.get("/image/{pose_id}")
async def get_image(pose_id: str):
    """Serve the original aesthetic image for a pose."""
    # Search through _search_cache for dynamic search results
    for results in _search_cache.values():
        for p in results:
            if p.id == pose_id and Path(p.image_path).exists():
                return FileResponse(p.image_path)

    # Search through POSE_DATABASE (seeded poses store image_path)
    for pose in POSE_DATABASE:
        if pose["id"] == pose_id:
            if "image_path" in pose and Path(pose["image_path"]).exists():
                return FileResponse(pose["image_path"])

    return JSONResponse(status_code=404, content={"error": "Image not found"})


@app.get("/wireframe/{pose_id}")
async def get_wireframe(pose_id: str):
    """Serve the wireframe PNG for the given pose ID."""
    if wireframe_gen is None:
        return JSONResponse(status_code=503, content={"error": "Server initialising"})

    path = wireframe_gen.get_wireframe_path(pose_id)
    if path is None:
        return JSONResponse(
            status_code=404,
            content={"error": f"Wireframe not found for pose '{pose_id}'"},
        )
    return FileResponse(path, media_type="image/png")


@app.get("/search_poses")
async def search_poses_endpoint(query: str, max_results: int = 8):
    """Manual pose search by keyword (used by the search bar in the carousel)."""
    if not query or len(query.strip()) < 2:
        return JSONResponse(status_code=400, content={"error": "Query too short"})

    query = query.strip()[:100]

    if query in _search_cache:
        results = _search_cache[query]
    else:
        if pose_searcher is None:
            return JSONResponse(status_code=503, content={"error": "Searcher not ready"})
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, pose_searcher.search, query, max_results)
        _search_cache[query] = results
        # Register in POSE_DATABASE so /image/ works
        local_ip = get_local_ip()
        for r in results:
            if not any(p["id"] == r.id for p in POSE_DATABASE):
                POSE_DATABASE.append({
                    "id":         r.id,
                    "name":       r.name,
                    "category":   "solo",
                    "image_url":  f"/image/{r.id}",
                    "image_path": r.image_path,
                })

    local_ip = get_local_ip()
    return {
        "query": query,
        "poses": _poses_payload(results, local_ip),
    }


@app.get("/search_wireframe/{pose_id:path}")
async def get_search_wireframe(pose_id: str):
    for results in _search_cache.values():
        for pose in results:
            if pose.id == pose_id:
                if pose.wireframe_path and Path(pose.wireframe_path).exists():
                    return FileResponse(pose.wireframe_path, media_type="image/png")
                return JSONResponse(status_code=404, content={"error": "Wireframe not ready"})
    return JSONResponse(status_code=404, content={"error": "Pose not found"})


# ---------------------------------------------------------------------------
# WebSocket endpoint — coaching + scene-aware pose updates
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_coaching(ws: WebSocket):
    """WebSocket protocol:

    Client → Server:  binary JPEG frames
    Server → Client:
        {"type": "status",       "connected": true}           — on connect
        {"type": "coaching",     "message": "..."}             — pose tip
        {"type": "poses_update", "poses": [...], "scene": {}}  — new scene-matched poses
    """
    await ws.accept()
    client = ws.client
    logger.info("WebSocket connected: %s", client)

    local_ip = get_local_ip()

    await ws.send_text(json.dumps({"type": "status", "connected": True}))

    try:
        while True:
            data = await ws.receive_bytes()

            if gemini_coach is None:
                continue

            # ── 1. Pose coaching tip (every 5 s) ──
            tip = await gemini_coach.analyze_frame(data)
            if tip:
                await ws.send_text(json.dumps({"type": "coaching", "message": tip}))

            # ── 2. Scene analysis (every 10 s) ──
            ctx = await gemini_coach.analyze_scene(data)
            if ctx is None:
                continue  # cooldown not elapsed

            query = _build_scene_query(ctx)
            last_query = _ws_last_query.get(id(ws), "")

            if query == last_query:
                continue  # same scene, no need to refresh

            logger.info("Scene changed → '%s' (was '%s')", query, last_query)
            _ws_last_query[id(ws)] = query

            # ── 3. Fetch / serve matching poses ──
            if query not in _search_cache:
                if pose_searcher is None:
                    continue
                # Run in background so we don't block other WebSocket messages.
                loop = asyncio.get_running_loop()
                results: list[SearchedPose] = await loop.run_in_executor(
                    None, pose_searcher.search, query, 8
                )
                _search_cache[query] = results
                # Register in POSE_DATABASE for /image/ endpoint
                for r in results:
                    if not any(p["id"] == r.id for p in POSE_DATABASE):
                        POSE_DATABASE.append({
                            "id":         r.id,
                            "name":       r.name,
                            "category":   ctx.get("people", "solo"),
                            "image_url":  f"/image/{r.id}",
                            "image_path": r.image_path,
                        })
            else:
                results = _search_cache[query]

            if not results:
                logger.warning("No pose results for scene query: %s", query)
                continue

            # ── 4. Push poses update to client ──
            payload = json.dumps({
                "type":   "poses_update",
                "scene":  ctx,
                "query":  query,
                "poses":  _poses_payload(results, local_ip),
            })
            await ws.send_text(payload)
            logger.info(
                "Pushed %d scene-matched poses to %s", len(results), client
            )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: %s", client)
        _ws_last_query.pop(id(ws), None)
    except Exception:
        logger.exception("WebSocket error")
        _ws_last_query.pop(id(ws), None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=SERVER_PORT,
        log_level="info",
    )
