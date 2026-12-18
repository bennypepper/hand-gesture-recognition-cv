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
# (On cloud-synced folders, add `--link-mode=copy` if hardlinks are unsupported)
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

## 3. Dataset (`7,440` Frames Across `8` Recording Groups)

Each recording session writes landmarks directly into `data/landmarks_dataset.csv` (`68` columns: metadata + 21 `x,y,z` coordinates, no raw images stored):

```powershell
uv run python scripts/collect_data.py --person subject1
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

**Current Dataset Coverage (`data/landmarks_dataset.csv`):** **`7,440` labeled frames** from **4 team members across 8 recording groups**, nearly balanced between **Right (`3,970`, 53.4%)** and **Left (`3,470`, 46.6%)** hands across varied distances, wrist tilt angles, lighting conditions, and relaxed `neutral` rejection poses.

---

## 4. Training & GroupKFold Evaluation

Run full 5-Fold `GroupKFold` (`person_id`) evaluation across all 8 recording groups, retrain Stage 2 & Stage 3 on all `7,440` samples, and regenerate reports/charts:

```powershell
uv run python scripts/train_and_evaluate.py
```

**Latest Benchmark Results (`7,440` Samples, 5-Fold `GroupKFold`):**
- **Stage 1: Rule-Based** — `81.26% ± 4.98%` Acc | `81.01%` Macro-F1 | `0.024 ms/frame`
- **Stage 2A: RBF SVM** *(Stage 2 Winner)* — `89.82% ± 11.27%` Acc (`92.50%` overall) | `89.87%` Macro-F1 | `0.648 ms/frame`
- **Stage 2B: Random Forest** — `86.94% ± 13.86%` Acc | `87.06%` Macro-F1 | `13.354 ms/frame`
- **Stage 3: MLP Neural Net** *(Overall Winner)* — **`92.01% ± 8.87%` Acc (`94.15%` overall)** | **`91.70%` Macro-F1** | **`0.470 ms/frame`**

**Generated Outputs:**
- Trained pipelines: `assets/models/stage2_classical.joblib` (RBF SVM) and `assets/models/stage3_mlp.joblib` (MLP Neural Net)
- Reports & charts in `reports/`:
  - `benchmark_summary.md` & `benchmark_summary.json`
  - `accuracy_comparison.png`
  - `confusion_matrix_stage1.png`, `confusion_matrix_stage2.png`, `confusion_matrix_stage3.png`
- Evaluation notebook: `Hand_Gesture_Recognition_Evaluation.ipynb` — pre-executed walkthrough covering the dataset audit (`7,440` frames), 81-dim feature invariance tests, 5-Fold `GroupKFold` benchmark results, confusion matrices, CPU inference latency, and temporal stabilizer simulation (note: live webcam capture and audio playback run natively via `python -m hand_gesture.app` or `run.bat`)

---

## 5. Testing

Run the automated unit test suite (safe in headless environments):

```powershell
uv run pytest -v
```

Latest verification: **`44 / 44` tests passed**.

---

## 6. Team (4 Members) & Roles

| Name | NIM | Role | Focus & Contributions |
| :--- | :---: | :--- | :--- |
| **Benedict Michael Pepper** | `312310007` | System Architect & ML | End-to-end pipeline (21-landmark, 81 invariant features, HUD, Supertonic 3 audio), 3-stage `GroupKFold` training, additional dataset sessions |
| **Djoel Gemah Ananta Lawotjo** | `312310013` | Data (L/R) & Testing | Right/Left dataset acquisition (`1,063` frames), cross-subject & real-time stability testing, live demo prep |
| **Infinitio Vitacielo Jefferson** | `312310020` | Data, QA & Documentation | Gesture dataset acquisition, HUD/audio UX QA across webcams, documentation & presentation materials |
| **Yudhistira Nalendra Aryadhewa Az-zhafir** | `312310032` | Data (L/R) & Error Analysis | Right/Left dataset acquisition (`1,021` frames), `neutral` rejection curation, confusion matrix error analysis |

**Demo Checklist:**
1. Pull latest `main`, run `uv sync --python 3.11 --link-mode=copy`, and ensure `assets/models/hand_landmarker.task` is downloaded.
2. Launch `.\run.bat` (auto-loads Stage 3 MLP `92.01%`), press `L` to toggle landmark indices `0–20`, and press `1` / `2` / `3` live to compare Rule-Based, RBF SVM, and MLP.
3. Run `uv run pytest -v` and verify all 4 voice clips on laptop speakers before live demonstrations.
