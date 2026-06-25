# Video Surveillance Classifier

OpenAI-powered Python agent that accepts a video file, samples timestamped frames, and asks an OpenAI multimodal model to detect offensive content and suspicious activity. It produces a structured JSON report with risk level, evidence timestamps, confidence, and recommended action.

The implementation uses the OpenAI Responses API with image inputs and structured JSON output. The default model is configurable through `OPENAI_MODEL` and is set to `gpt-5.5` to match the current OpenAI docs snapshot used while building this project.

## What It Detects

- Offensive content: sexual content, graphic violence, hate or extremist symbols, harassment or threats, self-harm indicators, illicit drugs, weapon display, profane or abusive text.
- Suspicious activity: trespassing, loitering, tailgating, fighting or assault, theft, vandalism, abandoned objects, weapon possession, forced entry, crowd disturbance, camera tampering, smoke or fire, falls or medical emergencies, unsafe vehicle activity.

The agent reports only observable evidence from sampled frames. It does not identify people, infer protected traits, or make definitive criminal accusations.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY`.

### Installing opencv-python (video analysis backend)

`opencv-python` ships as a compiled binary wheel and is declared as an **optional** dependency under the `[video]` extra. `pip install -e .` succeeds without it; the CLI and web server require it only when actually analysing a video.

Install it whenever your network allows:

```powershell
pip install -e .[video]
```

#### Network-restricted environments (files.pythonhosted.org blocked)

If `files.pythonhosted.org` returns HTTP 403, all three options below work around it.

**Option 1 – local wheelhouse** (recommended for air-gapped machines):

Download the wheel on an approved machine, copy it to `wheelhouse/`, then install:

```powershell
# On the internet-connected machine:
pip download "opencv-python>=4.9.0.80" -d wheelhouse --no-deps

# On the restricted machine:
pip install --no-index --find-links wheelhouse "opencv-python>=4.9.0.80"
```

**Option 2 – corporate PyPI mirror** (if your org runs Nexus/Artifactory):

```powershell
pip install --index-url https://your-corporate-pypi-mirror.example.com/simple -e .[video]
```

Copy [pip.ini.example](pip.ini.example) to `%APPDATA%\pip\pip.ini` and replace the placeholder host to make the mirror permanent.

**Option 3 – python-dotenv from GitHub** (pure-Python dep, no binary needed):

```powershell
pip install "git+https://github.com/theskumar/python-dotenv.git@v1.0.1"
```

The project pins the OpenAI Python SDK to the `2.31.x` line because it supports the Responses API used here.

## Usage

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" --output reports\clip-report.json
```

Useful options:

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" `
  --seconds-per-frame 1.5 `
  --max-frames 32 `
  --image-detail low `
  --context "Warehouse loading dock after-hours camera" `
  --save-frames sampled_frames `
  --output reports\clip-report.json
```

Run without calling OpenAI to verify video loading and sampling:

```powershell
video-safety-agent "C:\path\to\camera_clip.mp4" --dry-run --save-frames sampled_frames
```

## Web Upload Interface

Start the Python web app:

```powershell
video-safety-web --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

The web app uploads videos into `uploads/`, runs the same sampler and OpenAI analysis agent as the CLI, renders the report in the browser, and provides a JSON download link. Use the `Dry run` checkbox to validate upload and sampling without making an OpenAI API call.

## Output Shape

The CLI writes JSON like:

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

## Notes

- This is a review assistant, not an enforcement system. Use human review for high-impact decisions.
- The video is represented by sampled frames, so events between sampled timestamps can be missed. Lower `--seconds-per-frame` or increase `--max-frames` for denser coverage.
- `--image-detail low` is fast and cost-aware. Use `high`, `original`, or `auto` when small objects, text, or fine visual details matter.
