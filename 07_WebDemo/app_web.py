"""FastAPI upload-only website for the final UCF101 RGB + pose demo.

Run locally:
    uvicorn app_web:app --host 0.0.0.0 --port 7860

The page analyses uploaded clips with the published three-clip, video-level
R(2+1)D-18 recipe and the optional pose late fusion.  It also accepts a still
image and labels it as a single-frame check: the picture is repeated into a
16-frame clip and the prediction is drawn back onto that picture.  The
webcam/live page was removed because arbitrary webcam video is outside the
UCF101 domain and its labels were not reliable enough to present as results.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "web"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED = VIDEO_SUFFIXES | IMAGE_SUFFIXES
MAX_VIDEO_BYTES = 300 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

from final_inference import MODEL_INFO, get_recognizer  # noqa: E402

LOGGER = logging.getLogger("jointrgbpose.web")

SAMPLES = [
    {"id": "biking", "label": "Biking", "url": "/static/samples/biking.mp4", "file": "biking.mp4"},
    {"id": "archery", "label": "Archery", "url": "/static/samples/archery.mp4", "file": "archery.mp4"},
    {
        "id": "makeup",
        "label": "ApplyEyeMakeup",
        "url": "/static/samples/apply_eye_makeup.mp4",
        "file": "apply_eye_makeup.mp4",
    },
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await run_in_threadpool(get_recognizer)
        LOGGER.info("Final RGB model loaded.")
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Could not preload the final model: %s", exc)
    yield


app = FastAPI(title="JointRGB-Pose Final Demo", version="2.2", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((ROOT / "templates" / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": MODEL_INFO["name"], "time": time.time()}


@app.get("/api/info")
async def info() -> dict:
    return {
        "model": MODEL_INFO,
        "samples": SAMPLES,
        "accepts_images": True,
        "note": "Upload a video or a still image. Results are computed live.",
    }


@app.get("/api/samples")
async def samples() -> dict:
    return {"samples": SAMPLES}


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    use_pose: bool = Form(True),
) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        return JSONResponse(
            {
                "ok": False,
                "error": (
                    f"Unsupported file type {suffix!r}. Use MP4, AVI, MOV, MKV, WEBM, "
                    "JPG, PNG, WEBP or BMP."
                ),
            },
            status_code=400,
        )

    is_image = suffix in IMAGE_SUFFIXES
    limit = MAX_IMAGE_BYTES if is_image else MAX_VIDEO_BYTES
    limit_label = "20 MB" if is_image else "300 MB"
    media_label = "Image" if is_image else "Video"

    run_id = uuid.uuid4().hex[:12]
    upload_path = UPLOAD_DIR / f"{run_id}{suffix}"
    size = 0
    try:
        with open(upload_path, "wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    handle.close()
                    upload_path.unlink(missing_ok=True)
                    return JSONResponse(
                        {"ok": False, "error": f"{media_label} is larger than {limit_label}."},
                        status_code=413,
                    )
                handle.write(chunk)
    finally:
        await file.close()

    if size == 0:
        upload_path.unlink(missing_ok=True)
        return JSONResponse(
            {"ok": False, "error": "The uploaded file is empty."},
            status_code=400,
        )

    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        recognizer = await run_in_threadpool(get_recognizer)
        analyzer = recognizer.analyze_image if is_image else recognizer.analyze_video
        result = await run_in_threadpool(
            analyzer,
            upload_path,
            output_dir=run_dir,
            use_pose=bool(use_pose),
        )
    except ValueError as exc:
        LOGGER.warning("Invalid media for %s: %s", upload_path, exc)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Analysis failed for %s", upload_path)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    finally:
        upload_path.unlink(missing_ok=True)

    result["run_id"] = run_id
    result["upload_bytes"] = size
    result["media_type"] = "image" if is_image else "video"
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app_web:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
        reload=False,
    )
