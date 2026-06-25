# Video Surveillance Classifier

OpenAI-powered Python agent that accepts a video file, samples timestamped frames, and asks an OpenAI multimodal model to detect offensive content and suspicious activity. It produces a structured JSON report with risk level, evidence timestamps, confidence, and recommended action.

The implementation uses the OpenAI Responses API with image inputs and structured JSON output. The default model is configurable through `OPENAI_MODEL` and is set to `gpt-5.5`.

## Pipeline

```
  Video file
  (.mp4 / .mov / .avi …)
        |
        v
  Frame Sampler
  (samples 1 frame every N seconds)
  [backend: ffmpeg+Pillow  or  opencv-python]
        |
        v
  OpenAI Multimodal API
  (gpt-5.5 — Responses API with structured JSON output)
        |
        v
  JSON Report
  overall_risk · offensive_content[] · suspicious_activities[]
  timestamps · confidence · recommended_action
        |
       / \
      /   \
     v     v
  CLI      Web UI
  file     browser
```

## What It Detects

- **Offensive content**: sexual content, graphic violence, hate or extremist symbols, harassment or threats, self-harm indicators, illicit drugs, weapon display, profane or abusive text.
- **Suspicious activity**: trespassing, loitering, tailgating, fighting or assault, theft, vandalism, abandoned objects, weapon possession, forced entry, crowd disturbance, camera tampering, smoke or fire, falls or medical emergencies, unsafe vehicle activity.

The agent reports only observable evidence from sampled frames. It does not identify people, infer protected traits, or make definitive criminal accusations.

---

## Requirements

| Requirement | Version |
|---|---|
| Python | ≥ 3.10 |
| openai SDK | 2.31.x |
| python-dotenv | ≥ 1.0.1 |
| Video backend | cv2 **or** ffmpeg + Pillow (see below) |

---

## Setup

```
  1. pip install -e .
           |
           v
  2. Set OPENAI_API_KEY in .env
           |
           v
  3. Install a video backend
         |           |
         v           v
    ffmpeg         opencv-python
    (WinGet)       (PyPI / wheelhouse)
         |           |
         +-----------+
               |
               v
  4. Start the app
     python -m video_surveillance_classifier.web
               |
               v
     http://127.0.0.1:8000
```

### 1 — Clone and install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

This installs the core runtime (`openai`, `python-dotenv`) and registers the `video-safety-agent` and `video-safety-web` console scripts.

### 2 — Configure the API key

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your key:

```text
OPENAI_API_KEY=sk-...
```

### 3 — Install a video backend

The app automatically uses whichever backend is available, preferring cv2.

#### Option A — ffmpeg (recommended when PyPI is network-restricted)

Install via WinGet (downloads from GitHub, no PyPI required):

```powershell
winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
```

Then install Pillow (pure-Python, installable from GitHub when PyPI is blocked):

```powershell
pip install "git+https://github.com/python-pillow/Pillow.git@11.2.1"
```

No restart of the terminal is required — the app discovers the WinGet ffmpeg installation automatically.

#### Option B — opencv-python (when PyPI / files.pythonhosted.org is accessible)

```powershell
pip install -e .[video]
```

If your network blocks `files.pythonhosted.org` (HTTP 403), download the wheel on an approved machine and install from a local wheelhouse:

```powershell
# On an internet-connected machine:
pip download "opencv-python>=4.9.0.80" -d wheelhouse --no-deps

# On the restricted machine:
pip install --no-index --find-links wheelhouse "opencv-python>=4.9.0.80"
```

Or point pip at a corporate PyPI mirror by copying [pip.ini.example](pip.ini.example) to `%APPDATA%\pip\pip.ini` and replacing the placeholder host.

---

## Running the Tests

```powershell
pip install pytest
pytest
```

If `pytest` itself cannot be downloaded, use the offline runner:

```powershell
python -c "
import importlib.util, pathlib
files = sorted(pathlib.Path('tests').glob('test_*.py'))
total = passed = 0
for f in files:
    spec = importlib.util.spec_from_file_location(f.stem, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for n in dir(m):
        if n.startswith('test_') and callable(getattr(m, n)):
            total += 1
            getattr(m, n)()
            passed += 1
print(f'Tests: {passed}/{total} passed')
"
```

Expected output: `Tests: 6/6 passed`

---

## Running the Web App

```powershell
python -m video_surveillance_classifier.web --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000> in your browser.

The web app uploads videos into `uploads/`, runs the sampler and OpenAI analysis agent, renders the report in the browser, and provides a JSON download link. Use the **Dry run** checkbox to validate upload and frame sampling without making an OpenAI API call.

---

## CLI Usage

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" --output reports\clip-report.json
```

Common options:

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" `
  --seconds-per-frame 1.5 `
  --max-frames 32 `
  --image-detail low `
  --context "Warehouse loading dock after-hours camera" `
  --save-frames sampled_frames `
  --output reports\clip-report.json
```

Validate video loading and sampling without calling OpenAI:

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" --dry-run --save-frames sampled_frames
```

---

## Output Shape

```json
{
  "source_video": "C:\\path\\to\\camera_clip.mp4",
  "model": "gpt-5.5",
  "sample": {
    "duration_sec": 42.5,
    "fps": 30.0,
    "frame_count": 1275,
    "sampled_frame_count": 22,
    "frames": [
      { "frame_number": 0, "timestamp_sec": 0.0, "width": 960, "height": 540 }
    ]
  },
  "analysis": {
    "overall_risk": "medium",
    "contains_offensive_content": false,
    "contains_suspicious_activity": true,
    "summary": "...",
    "suspicious_activities": []
  }
}
```

---

## Notes

- This is a review assistant, not an enforcement system. Use human review for high-impact decisions.
- The video is represented by sampled frames, so events between sampled timestamps can be missed. Lower `--seconds-per-frame` or increase `--max-frames` for denser coverage.
- `--image-detail low` is fast and cost-aware. Use `high`, `original`, or `auto` when small objects, text, or fine visual details matter.
- The OpenAI SDK is pinned to `2.31.x` because it supports the Responses API used by this project.
