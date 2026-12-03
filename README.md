# Real-Time 21-Landmark Hand Gesture Recognition with Voice Feedback

**Computer Vision 2026 (Semester 7 — Final Project, Topic 3)**  
Offline, CPU-only Windows desktop webcam pipeline powered by Google's **MediaPipe Tasks API (`HandLandmarker`)**, an 81-dimensional mirror- & scale-invariant feature extractor, a 3-stage progressive classifier benchmark, temporal debouncing, and pre-generated **Supertonic 3 (`F1`)** Indonesian voice clips.

---

## Target Gestures & Voice Outputs

| Key | Label | Hand Pose | Voice Clip (`assets/audio/`) |
| :---: | :--- | :--- | :--- |
| `1` | `jempol` | Thumb extended upward/outward; 4 fingers curled | `jempol.wav` (*"Jempol."*) |
| `2` | `telapak_terbuka` | All 5 fingers extended and separated | `telapak_terbuka.wav` (*"Telapak terbuka."*) |
| `3` | `mengepal` | All 5 fingers curled into a closed fist | `mengepal.wav` (*"Mengepal."*) |
| `4` | `ok` | Thumb (`4`) & index (`8`) tips pinched; middle, ring, pinky extended | `ok.wav` (*"Oke."*) |
| `5` | `neutral` | Transitional / relaxed / ambiguous hand poses (rejection class) | *(Silent)* |

---

## 1. Quick Start

> **Prerequisite:** Install [`uv`](https://docs.astral.sh/uv/) (Python 3.11 environment is managed automatically).

```powershell
# 1. Create/sync the Python 3.11 virtual environment
# (If the repo is inside OneDrive, add `--link-mode=copy`)
uv sync --python 3.11 --link-mode=copy

# 2. Download the MediaPipe HandLandmarker Tasks model (~7.8 MB, gitignored)
uv run python scripts/download_model.py

# 3. Run the live webcam app (auto-selects Stage 3 -> Stage 2 -> Stage 1 fallback)
uv run python -m hand_gesture.app
```

> **Windows 1-Click Launcher:** Double-click `run.bat` to launch the live app (auto-runs `uv sync` and `download_model.py` if missing), or run `run.bat collect --person nama`, `run.bat train`, or `run.bat test` from Command Prompt / PowerShell.

> **Audio clips included:** The 4 Indonesian `.wav` clips in `assets/audio/` are pre-generated and committed to the repository, so teammates do **not** need to install `supertonic`.

---

## 2. Running the Live Webcam App

```powershell
uv run python -m hand_gesture.app [OPTIONS]
```

**CLI Flags:**
- `--camera <int>` — Webcam device index (default: `0`; try `1` if you have multiple cameras)
- `--stage {auto,1,2,3}` — Startup classifier stage (default: `auto`, selecting Stage 3 → Stage 2 → Stage 1)
- `--no-mirror` — Disable horizontal selfie flip
- `--width <int>` / `--height <int>` — Capture resolution (default: `1280x720`)

**Live Keyboard Hotkeys:**
- `1` / `2` / `3` — Switch between **Stage 1 (Rule-Based)**, **Stage 2 (Classical ML)**, and **Stage 3 (MLP Neural Net)** live
- `C` — Switch / cycle between connected webcams live
- `L` — Toggle landmark index numbers (`0–20`) next to the 21 hand joints
- `M` — Mute / unmute voice feedback
- `F` — Toggle horizontal mirror flip
- `Q` or `Esc` — Quit

---

## 3. Collecting the 5-Person Dataset

Each teammate records landmarks directly into `data/landmarks_dataset.csv` (`68` columns: metadata + 21 `x,y,z` coordinates, no raw images stored):

```powershell
uv run python scripts/collect_data.py --person benny
```

**Controls inside collector:**
- `1–5` — Select active gesture (`1: jempol`, `2: telapak_terbuka`, `3: mengepal`, `4: ok`, `5: neutral`, auto-pauses recording)
- `SPACE` — Start/pause burst recording (~10 samples/sec)
- `U` or `Backspace` — Undo the last recording burst
- `R` — Reset all unsaved samples for the active gesture class
- `X` — Reset / clear all unsaved samples in the current session
- `C` — Switch / cycle between connected webcams live
- `S` or `Q` — Save buffered samples and exit
- `Esc` (or closing the window) — Cancel and discard all unsaved samples without modifying the CSV

**Team Target:** **150 samples per class per person** (5 teammates × 5 classes = **3,750 frames total**). Vary:
- Both **Left** and **Right** hands
- 3 camera distances (~35 cm close, ~60 cm medium, ~90 cm far)
- Wrist roll/tilt angles (`±25°`) and room lighting conditions
- `neutral`: relaxed open hand, pointing, peace sign, and transition frames between gestures

---

## 4. Training & Leave-One-Person-Out (LOPO) Evaluation

Once all teammates' samples are merged into `data/landmarks_dataset.csv`, train Stage 2 & Stage 3 and generate all benchmark reports:

```powershell
uv run python scripts/train_and_evaluate.py
```

**Generated Outputs:**
- Trained pipelines: `assets/models/stage2_classical.joblib` (best of tuned RBF SVM & Random Forest) and `assets/models/stage3_mlp.joblib`
- Reports & slide charts in `reports/`:
  - `benchmark_summary.md` & `benchmark_summary.json` (LOPO accuracy, Macro-F1, inference latency)
  - `accuracy_comparison.png`
  - `confusion_matrix_stage1.png`, `confusion_matrix_stage2.png`, `confusion_matrix_stage3.png`

---

## 5. Testing

Run the automated unit test suite (safe in headless environments):

```powershell
uv run pytest -v
```

---

## 6. 5-Person Team Workflow

| Member | Focus Area | Primary Files |
| :---: | :--- | :--- |
| **1** | Vision & HUD Frontend | `src/hand_gesture/detector.py`, `src/hand_gesture/hud.py` |
| **2** | Feature Engineering & Dataset Tooling | `src/hand_gesture/features.py`, `scripts/collect_data.py` |
| **3** | Classifiers & LOPO Benchmarking | `src/hand_gesture/classifiers/`, `scripts/train_and_evaluate.py` |
| **4** | Temporal Logic & Audio Engine | `src/hand_gesture/stabilizer.py`, `src/hand_gesture/audio.py`, `scripts/generate_audio.py` |
| **5** | App Integration, QA & Presentation | `src/hand_gesture/app.py`, `tests/`, classroom demo & slides |

**Collaboration Checklist:**
1. Pull latest `main`, run `uv sync --python 3.11 --link-mode=copy`, and ensure `assets/models/hand_landmarker.task` is downloaded.
2. Each member collects `150 × 5 = 750` labeled frames with their own `--person <name>` into `data/landmarks_dataset.csv`.
3. Run `uv run python scripts/train_and_evaluate.py` on the combined 5-person dataset so `app.py` auto-loads Stage 3 (MLP) while keeping `1`/`2`/`3` live switching for the presentation demo.
4. Run `uv run pytest -v` and test all 4 gestures live on laptop speakers before class.
