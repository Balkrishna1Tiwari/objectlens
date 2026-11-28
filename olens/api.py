"""FastAPI surface: search the indexed objects by text, and see the crops."""
from __future__ import annotations

import base64
import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import INDEX, ROOT, SETTINGS
from .draw import crop_thumbnail, draw_results
from .pipeline import Objectlens, read_image
from .store import ObjectStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

STATE: dict = {}


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=12, ge=1, le=50)
    class_filter: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        store = ObjectStore.load(INDEX)
        log.info("loaded index: %s objects", len(store))
    except FileNotFoundError:
        log.warning("no index found; starting empty. run scripts/build_index.py")
        store = None
    STATE["lens"] = Objectlens(store=store)
    yield
    STATE.clear()


app = FastAPI(
    title="Objectlens",
    description="Open-vocabulary object search: YOLO proposes regions, CLIP decides what matches.",
    version="1.0.0",
    lifespan=lifespan,
)


def lens() -> Objectlens:
    instance = STATE.get("lens")
    if instance is None:
        raise HTTPException(status_code=503, detail="still loading")
    return instance


@app.get("/api/health")
def health() -> JSONResponse:
    instance = STATE.get("lens")
    if instance is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return JSONResponse({"status": "ok", **instance.stats()})


@app.post("/api/search")
def search(request: SearchRequest) -> dict:
    return lens().search(request.query, k=request.k, class_filter=request.class_filter)


@app.get("/api/classes")
def classes() -> dict:
    """Detector classes present in the index, for the optional filter. These do
    not constrain search - they are a convenience, not the vocabulary."""
    return {"classes": lens().store.class_counts()}


@app.get("/api/image/{name}")
def image(name: str, boxes: str = "", highlight: int = 1):
    """Serve an indexed image, optionally with result boxes drawn on it.

    The filename is resolved against the index rather than the filesystem, so a
    traversal like ../../etc/passwd cannot reach anything: a path that is not
    already an indexed image is a 404.
    """
    instance = lens()
    match = next(
        (p for p in instance.store.images() if Path(p).name == name), None
    )
    if match is None:
        raise HTTPException(status_code=404, detail="not an indexed image")

    frame = read_image(Path(match))
    if boxes:
        try:
            parsed = [
                [int(v) for v in group.split(",")] for group in boxes.split(";") if group
            ]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="malformed boxes") from exc
        labels = [f"#{i + 1}" for i in range(len(parsed))]
        frame = draw_results(frame, parsed, labels, highlight=highlight)

    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="encode failed")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.get("/api/crop/{object_id}")
def crop(object_id: int):
    instance = lens()
    if object_id < 0 or object_id >= len(instance.store):
        raise HTTPException(status_code=404, detail="no such object")
    record = instance.store.records[object_id]
    frame = read_image(Path(record.image_path))
    thumbnail = crop_thumbnail(frame, record.box)
    ok, buffer = cv2.imencode(".jpg", thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="encode failed")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


WEB = ROOT / "web"
if WEB.exists():
    app.mount("/static", StaticFiles(directory=str(WEB)), name="static")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(str(WEB / "index.html"))
