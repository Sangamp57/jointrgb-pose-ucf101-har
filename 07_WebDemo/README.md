# Web demo

Upload-only FastAPI website for the final UCF101 RGB + pose model. It returns a
top-5 prediction, a pose skeleton and an annotated clip or image.

The demo is intentionally upload-only. Live webcam input was removed because
arbitrary webcam video is outside the UCF101 training domain.

## What it needs

The model weights are distributed separately from Git. Place these files at the
repository root before building or running:

```text
05_Models/final_r2plus1d_18/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt.json
```

`yolov8n-pose.pt` is already included in this folder.

## Run with Docker

From the repository root:

```powershell
docker build -f 07_WebDemo/Dockerfile -t jointrgb-pose-demo .
docker run --rm -p 7860:7860 jointrgb-pose-demo
```

Open <http://localhost:7860>.

## Run locally

```powershell
cd 07_WebDemo
python -m pip install -r requirements_web.txt
uvicorn app_web:app --host 0.0.0.0 --port 7860
```

The local path resolver looks for checkpoints in `../05_Models`.

## API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Upload page |
| `/health` | GET | Health check |
| `/api/info` | GET | Model and runtime information |
| `/api/samples` | GET | Sample clip metadata |
| `/api/analyze` | POST | Upload and analyse a video or image |

## Video and image modes

- **Video:** three evenly spaced 16-frame clips at 15 fps, 112 × 112, averaged.
  This is the benchmark recipe.
- **Image:** the still is repeated into a 16-frame clip. This is an exploratory
  single-frame check, not video benchmark accuracy.

Fusion scores are ranking scores, not calibrated probabilities.

## Known limitation

One external cricket clip failed: RGB top-1 was FrisbeeCatch at 71.5%, fusion
kept FrisbeeCatch at 0.643, and CricketShot was fifth at 0.016. This is one
failure case, not an external accuracy estimate.
