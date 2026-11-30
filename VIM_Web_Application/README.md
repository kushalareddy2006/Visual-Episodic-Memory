# VIM · Visual Episodic Memory
**Your memories, intelligently retrieved.**

A local-first React/TypeScript + Tailwind + Recharts frontend with a FastAPI backend for existing Ego4D video and personal video workflows. This is a source distribution, not a compiled Windows executable. Your archived checkpoints, dataset and existing notebook artifacts are required for real inference; no fabricated metrics or demo predictions are bundled.

## Quick start (Windows / VS Code)

1. Extract this ZIP so that `E:\Computervision\VIM_Web_Application\setup.bat` exists. Do not replace `outputs`, `Dataset` or `final_approach`.
2. Open `27_Final_VIM_Web_Application.ipynb` (included, also separately available) in VS Code with the same working Python kernel used for Notebook 26. Run its read-only verification cells. It prints the precise Python executable and checks artifacts and Node.js. Install Node.js 20 or 22 LTS from https://nodejs.org/ if missing and reopen VS Code. Node/npm and package installation require internet on first setup, not during ordinary local inference.
3. In a **Command Prompt** terminal in VS Code, run:

```bat
cd /d E:\Computervision\VIM_Web_Application
set "VIM_PYTHON=C:\path\to\your\existing\python.exe"
setup.bat
start.bat
```

Replace `C:\path\to\your\existing\python.exe` with the exact path printed by Notebook 27. If the `python` command already points to that interpreter, omit `set VIM_PYTHON`. Setup only adds web dependencies to the existing Python environment and installs/builds the frontend; it avoids upgrading torch/transformers/ultralytics. If a CV package is missing, install only that package in the working environment (check existing versions first). `requirements.txt` lists the full dependency set for a new compatible environment. For PowerShell, use `$env:VIM_PYTHON='C:\...\python.exe'; .\setup.bat; .\start.bat` instead. The notebook also contains an optional setup cell and an optional backend launch cell, disabled by default.

4. Open **http://127.0.0.1:8000** in Chrome/Edge. API docs: http://127.0.0.1:8000/docs. Stop the server with Ctrl+C. Use only one server process (one CPU job worker, in-process jobs/model cache).

## Recommended presentation demo

- Overview: live video counts, index coverage, model registry presence, embeddings and detections.
- Library: choose an **Indexed** Ego4D clip, open it, ask an NLQ. Pick the expanded compact ranker; compare original and CLIP only. The five evidence thumbnails seek to corresponding video timestamps. Rankings are not probabilities or verified answers.
- Try a clip with a human narration bank, choose human narration assisted. It uses the original ranker and the Notebook 22 word/character TF-IDF rule; a missing signal falls back to original visual ranking and is labeled. MiniLM + narration is explicitly an experimental semantic fusion, not the exact selected Notebook 24 config.
- Upload a short (10–30 seconds) MP4 containing recognizable COCO objects. Choose YOLO26n + ByteTrack, 5 tracking samples/sec, confidence 0.25. Start processing; the progress reflects decoded frames. Use the visual-only ranker after indexing. For a lightweight demo use CLIP-only indexing. Faster R-CNN supports detection only; trackers run with YOLO. Existing indexed clips can add detections without recomputing CLIP features. Once an app index exists, it is reused; alternate detector/tracker reruns for that same app index are not implemented. Original caches remain intact.
- Ask “Where was the bottle last seen?”, “Show me all appearances of the bottle”, or “What objects were visible at this moment?” These use sampled predicted objects where available. Last-seen means last sampled observation, not a guaranteed location. For other questions the app returns ranked intervals, not natural-language factual claims about the scene.
- Detection & tracking: seek to observations and display boxes on evidence frames; filter class/track/confidence. First and last appearance are descriptive. The overlay is on sampled evidence images rather than a continuous video overlay.
- Re-identification: select a stored crop or upload an object image, compare DINOv2/HSV/CLIP similarity. Original crop embeddings are reused; new gallery crops are embedded lazily and cached. Gallery size is capped at 240 new crops per video (sampled representatives, not exhaustive). Click a result to open its source clip. Scores do not verify physical identity.
- Analytics: real CSV tables and charts by development, internal validation and independent-test scope. Detection AP is confidence-truncated. Missing files are explicitly labeled. No independent tracking or re-identification accuracy is claimed.

## Architecture and persistence

- `backend/store.py`: dataset discovery, read-only original SQLite, cached clip features from 18/25/26, separate upload registry and app index storage, actual artifact analytics.
- `backend/ranking.py`: 532-dimensional query-conditioned features, temporal proposal generation, two-view query encoding and rank fusion copied from Notebook 26.
- `backend/engine.py`: registry and SHA-256 checks of frozen ranker/encoder artifacts, lazily loaded CLIP, lexical narration scoring, optional MiniLM, structured object queries.
- `backend/jobs.py`: queued CPU indexing with actual progress, cancellation and per-video atomic final commit. CLIP at ~1 FPS; configurable detection/tracking sampling. A cancelled/failed partial job is cleaned and must restart that video; completed indexes survive restarts and skip repeated inference. In-memory job status does not survive a server restart.
- `backend/reid.py`: exact HSV histogram and DINOv2 CLS / CLIP embedding representations; cosine gallery matching.
- `backend/main.py`: REST endpoints, local file uploads, video byte-range serving, evidence frames, timeline, paginated data, React production build serving.
- `frontend/`: React/TypeScript, Lucide, Tailwind CSS and custom responsive theme, Recharts.

Reads original archived artifacts, with run discovery for 22/23B/24/25/26. Notebook 18 database is opened in SQLite read-only mode. Previous notebooks are never executed. All app writes go under `VIM_Web_Application/state/` (override `VIM_APP_STATE` if needed). Keep that folder to retain uploaded videos and new memory. It is not included in the ZIP. `VIM_PROJECT_ROOT` defaults to `E:\Computervision`; old archived Windows path prefixes are remapped to that root.

## Known limitations and verification

- The source notebook code was inspected; the actual E-drive dataset, databases and checkpoint binaries were not available in the build environment. Real model loading and accuracy must be validated on the laptop. No inference speed or accuracy is claimed for the web application itself.
- Four synthetic backend tests passed, including API inventory, byte-range media, frame rendering, object lookup, duplicate upload, background CLIP indexing with a test-only encoder stand-in, candidate ranking and CSV metrics discovery. TypeScript/TSX syntax passed via TypeScript transpilation. Full frontend dependency install, typecheck/build and browser rendering were blocked by npm DNS/network access here. Run `setup.bat` to compile on Windows; report any error. The app ships full frontend source, not precompiled frontend assets.
- Browser support varies by codec, especially AVI/MKV/HEVC. OpenCV may index a file even if browser playback fails. Use H.264/AAC MP4 for the presentation. No automatic transcoding is included.
- Existing video library uses file stems as dataset clip IDs; identical stems in different folders are not separately shown. On-demand decoding and repeated filesystem discovery may be slow on a large drive. Most historical object tracks cover only a pilot segment; context boxes cover only certain indexed clips.
- The memory explorer is an original SQLite record browser. New app-indexed records are accessible in the video library, object and timeline pages. Tracking identity metrics, spatial relation accuracy, continuous tracking overlays, motion-trajectory visualization and full independent detection benchmark are not implemented/verified. The About page describes the implemented pipeline, not a proof of novel algorithmic performance.
- The assistant is an evidence retrieval interface, not an LLM chat service. Conversation history is session-only. No paid API is used. MiniLM is optional and needs the saved local checkpoint or existing model cache.
- The service is intended for private single-user loopback use. Do not bind to a public IP or expose to the internet: no authentication or multi-user isolation is provided. Only known video and crop identifiers are served, not arbitrary file paths.

## Troubleshooting

| Problem | Action |
|---|---|
| `npm` not found | Install Node.js LTS and reopen VS Code. |
| `npm install` fails | Check internet, proxy or npm configuration; no dependency bundle is embedded. |
| Python import error | Use Notebook 26's interpreter; install missing web packages or the specific missing CV package. |
| Missing dataset / ranker | Verify E-drive directory layout; run Notebook 27 artifact checks. |
| Checkpoint fingerprint mismatch | Restore the original archived file. Do not bypass the hash check. |
| Video not playing | Use H.264 MP4; verify source via OpenCV and browser codec support. |
| Indexing slow | Use a short clip, YOLO or visual-only mode, lower tracking sample FPS. |
| Port 8000 busy | Stop the other process or use `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001` after frontend build. |
| Frontend missing | Run `setup.bat` (or `cd frontend`, `npm install`, `npm run build`). |
| Model search fails | Inspect exact API error and verify the model registry and archive; do not substitute arbitrary model weights. |

Run the synthetic backend tests from the app folder with the selected Python interpreter: `python -m pytest -q tests`. These tests create their own temporary fixture data, not fake results in the actual app.
