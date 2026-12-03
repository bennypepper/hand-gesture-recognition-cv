# Product Requirements Document (PRD) & Implementation Plan

**Project:** Real-Time 21-Landmark Hand Gesture Recognition with Voice Feedback  
**Course:** Computer Vision 2026 (Semester 7 — Final Project, Topic 3)  
**Team Size:** 5 Students  
**Target Environment:** Windows Laptops (CPU-only inference, Standard RGB Webcam, 100% Offline Live Demo)  
**Document Status:** Ready for Review & Approval (Pre-Implementation)

---

## 1. Executive Summary & Course Alignment

### 1.1 Course Brief (`Tugas Proyek.pdf` — Topik 3)
- **Hardware:** Standard RGB Webcam + Laptop Speaker
- **Goal:** Recognize hand gestures in real time to trigger distinct voice commands
- **Detection Target:** Detect **21 hand landmarks** per primary hand
- **Output Target:** Classify 4 target gestures — **Jempol** (Thumbs Up), **Telapak Terbuka** (Open Palm), **Mengepal** (Fist), and **Tanda OK** (OK Sign) — and speak 4 distinct voice outputs

### 1.2 Lecturer Direction
- No restriction on model family (`rule-based`, `classical ML`, or `deep learning`), and pretrained landmark detectors (MediaPipe) are permitted.
- **Core expectation:** Progressively improve the classification pipeline across iterations (*"ditingkatkan perlahan-lahan"*), ensuring **all 4 gestures reliably produce distinct voice outputs** while achieving the **highest real-world accuracy**.

### 1.3 Product Strategy
1. **Use Google's modern MediaPipe Tasks API (`HandLandmarker`)** for fast CPU-only 21-landmark detection (`30–60 FPS`), explicitly avoiding the deprecated `mp.solutions.hands` API.
2. **Build a 3-stage progressive classifier benchmark** on a shared multi-person landmark dataset:
   - **Stage 1:** Geometric Rule-Based Baseline (instant Day-1 working demo)
   - **Stage 2:** Classical ML (RBF SVM & Random Forest on 81 invariant features)
   - **Stage 3:** Lightweight Neural Network (MLPClassifier)
   - Ship the highest-accuracy model as the default, while keeping hotkeys (`1` / `2` / `3`) to switch models live during the presentation to demonstrate the accuracy progression.
3. **Use asynchronous pre-generated local voice clips** generated via **Supertonic 3 (`F1` female voice, `lang="id"`)**, eliminating TTS runtime latency, CPU contention, and campus Wi-Fi risk during the live classroom demo.

---

## 2. Confirmed Product & UX Decisions

| Decision Area | Approved Choice | Rationale |
| :--- | :--- | :--- |
| **Live App Interface** | **OpenCV Desktop Window with Translucent HUD** | Zero browser/GUI framework overhead; maintains 30–60 FPS on CPU; draws crisp 21 landmarks, joint indices `0–20`, confidence/stability bars, and FPS directly on the feed. |
| **Audio Model & Voice** | **Supertonic 3 (`F1` female voice, `lang="id"`, `total_steps=8`, 44.1 kHz)** | Verified locally via side-by-side listening comparison against F5-TTS Indo V2; `F1` sounds clean, natural, and generates locally on CPU in ~1.7–2.4s offline without needing reference-clip tuning. |
| **Audio Phrases** | Ultra-short Indonesian gesture names (no explainer tails):<br>• `jempol` → `"Jempol."`<br>• `telapak_terbuka` → `"Telapak terbuka."`<br>• `mengepal` → `"Mengepal."`<br>• `ok` → `"Oke."` | Crisp, unmistakable, fast playback (<1.5s), zero clutter during live demos. |
| **Audio Playback** | **Pre-generated `.wav` + Non-blocking `sounddevice` worker thread** | Zero CPU spike during live inference; latest-event preemption prevents audio queueing/spam. |
| **Temporal Triggering** | **Hold-to-Confirm (`0.35s`) + State-Change Trigger + `2.5s` Cooldown** | Prevents false triggers during hand transitions and stops audio from repeating 30 times/second while holding a gesture. |
| **Hand Scope** | **Single Primary Hand (`num_hands=1`), Left & Right supported** | Mirror-invariant canonical feature normalization handles both hands seamlessly without conflicting simultaneous triggers. |
| **Runtime Python Stack** | **Python 3.11 managed by `uv` (`pyproject.toml`)** | Avoids Python 3.14 wheel incompatibility (`mediapipe` requires compatible Python/wheels) and guarantees identical environments across all 5 teammates via `uv sync`. |

---

## 3. System Architecture

### 3.1 End-to-End Runtime Data Flow

```mermaid
flowchart TD
    CAM["RGB Webcam Frame (OpenCV BGR, 1280x720 -> RGB)"] --> MP["MediaPipe HandLandmarker (Tasks API, VIDEO mode, num_hands=1)"]
    MP -->|No hand detected| RESET["Reset Temporal Stabilizer -> Neutral"]
    MP -->|21 3D Landmarks + Handedness| FEAT["Feature Extractor (81-dim Mirror- & Scale-Invariant Vector)"]
    FEAT --> CLF["Active GestureClassifier (Stage 1 Rule / Stage 2 SVM-RF / Stage 3 MLP)"]
    CLF -->|"Prediction(label, confidence, probs)"| STAB["Temporal Stabilizer (0.35s Window, >=80% Consensus, >=0.70 Conf)"]
    STAB -->|Confirmed State Change| AUDIO["Async Audio Worker Thread (sounddevice + soundfile, 4 WAVs)"]
    MP --> HUD["OpenCV HUD Renderer (21 Landmarks, 0-20 Labels, Meters, FPS)"]
    CLF --> HUD
    STAB --> HUD
    AUDIO --> HUD
    HUD --> WIN["Desktop Display Window + Hotkey Controller (1/2/3, L, M, Q)"]
```

### 3.2 Gesture Classes (4 Active + 1 Rejection Class)

| Class ID | Label | Hand Pose Definition | Spoken Voice Clip |
| :--- | :--- | :--- | :--- |
| `0` | `jempol` | Thumb extended upward/outward; index, middle, ring, pinky curled into palm | `assets/audio/jempol.wav` (*"Jempol."*) |
| `1` | `telapak_terbuka` | All 5 fingers extended and separated | `assets/audio/telapak_terbuka.wav` (*"Telapak terbuka."*) |
| `2` | `mengepal` | All 5 fingers curled closed into a fist | `assets/audio/mengepal.wav` (*"Mengepal."*) |
| `3` | `ok` | Thumb tip (`4`) touching/pinching index tip (`8`) forming an O-ring; middle (`12`), ring (`16`), pinky (`20`) extended | `assets/audio/ok.wav` (*"Oke."*) |
| `4` | `neutral` | Transitional poses, relaxed open hand, pointing, peace sign, or ambiguous partial poses | *(Silent — no audio triggered)* |

> **Why `neutral` is mandatory:** Without an explicit rejection class (`neutral`) and confidence threshold (`0.70`), moving from `mengepal` to `telapak_terbuka` passes through intermediate shapes that force a 4-class classifier to fire false positives.

---

## 4. Technical Design Specifications

### 4.1 Landmark Detector (`src/hand_gesture/detector.py`)
- **API:** `mediapipe.tasks.vision.HandLandmarker` (`RunningMode.VIDEO`).
- **Model Asset:** Official Google `hand_landmarker.task` (float16, downloaded once via `scripts/download_model.py` into `assets/models/hand_landmarker.task`).
- **Configuration:**
  - `num_hands = 1`
  - `min_hand_detection_confidence = 0.6`
  - `min_hand_presence_confidence = 0.6`
  - `min_tracking_confidence = 0.6`
- **Monotonic Timestamp:** Use `int(time.perf_counter() * 1000)` strictly increasing per frame (MediaPipe `VIDEO` mode throws an error if timestamps go backwards or repeat).
- **Outputs per Frame:**
  - `landmarks_norm`: `np.ndarray` shape `(21, 3)` (image-normalized `x, y, z` for feature extraction)
  - `world_landmarks`: `np.ndarray` shape `(21, 3)` (metric 3D world coordinates when available)
  - `landmarks_px`: `np.ndarray` shape `(21, 2)` (pixel coordinates for OpenCV overlay)
  - `handedness`: `"Left"` or `"Right"` + score

### 4.2 Feature Engineering (`src/hand_gesture/features.py`)
Raw webcam coordinates depend on where the hand is in the frame, how close it is to the camera, and whether it is the left or right hand. We transform the `21 x 3` landmarks into a **fixed 81-dimensional invariant feature vector**:

1. **Canonical Spatial Normalization (63 dims):**
   - **Translation invariance:** Subtract wrist landmark `0`: `p_i = lm[i] - lm[0]`.
   - **Handedness invariance:** Note webcam frames are horizontally mirrored for natural selfie UX (`cv2.flip(frame, 1)`). If MediaPipe reports `"Left"` (canonical check), negate the x-axis (`p[:, 0] *= -1.0`) so both left and right hands map to one canonical hand orientation.
   - **Scale invariance:** Divide by palm reference length `scale = ||p[9] - p[0]||_2 + 1e-6` (wrist to middle-finger MCP).
   - Flatten `(21, 3)` → `63` features.

2. **Explicit Geometric Invariants (18 dims):**
   - **5 Fingertip-to-Wrist normalized distances:** `||p[tip] - p[0]||` for tips `[4, 8, 12, 16, 20]`.
   - **5 Finger Flexion Angles (cosine similarity):** Dot product cosine of proximal-to-distal joint vectors:
     - Thumb: `(2→3)` vs `(3→4)`
     - Index: `(5→6)` vs `(6→8)`
     - Middle: `(9→10)` vs `(10→12)`
     - Ring: `(13→14)` vs `(14→16)`
     - Pinky: `(17→18)` vs `(18→20)`
   - **4 Adjacent Fingertip Spread Distances (normalized by `scale`):**
     - `d(4, 8)` — **critical separator between `ok` (near 0) and `telapak_terbuka` (large)**
     - `d(8, 12)`, `d(12, 16)`, `d(16, 20)`
   - **4 Tip-to-PIP Extension Ratios:** `||p[tip]|| / (||p[pip]|| + 1e-6)` for index, middle, ring, pinky (`(8,6)`, `(12,10)`, `(16,14)`, `(20,18)`).

Total feature vector: `63 + 18 = 81` `float32` values.

### 4.3 Progressive 3-Stage Classifier Architecture (`src/hand_gesture/classifiers/`)
All classifiers implement a common protocol:

```python
@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
```

#### Stage 1: `RuleBasedClassifier` (Baseline)
- Deterministic rules using the 18 geometric invariants + canonical wrist-relative coordinates:
  - **Finger extension state (`is_ext`)**: tip-to-wrist distance > PIP-to-wrist distance × threshold and flexion cosine > threshold.
  - **`ok`**: `d(4, 8) < 0.45` (thumb-index pinch) AND middle, ring, pinky extended.
  - **`jempol`**: thumb extended (`cos_thumb > 0.65`, `d(4, 5)` away from palm) AND index, middle, ring, pinky curled.
  - **`telapak_terbuka`**: all 4 non-thumb fingers extended AND thumb not curled across palm AND `d(4, 8) >= 0.45`.
  - **`mengepal`**: all 4 non-thumb fingers curled AND thumb curled/tucked near index MCP/PIP (`d(4, 5) < 0.65` or `d(4, 9) < 0.70`).
  - Otherwise returns `neutral` with confidence `0.50`.

#### Stage 2: `ClassicalMLClassifier` (SVM & Random Forest)
- Trained on the 81-dim feature vector via `scikit-learn`:
  - **Candidate 2A:** `Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, class_weight="balanced"))])`
  - **Candidate 2B:** `RandomForestClassifier(n_estimators=200, max_depth=16, class_weight="balanced", random_state=42)`
- Tuned via cross-validation (`GridSearchCV` over `C` and `gamma` for SVM; `n_estimators` and `max_depth` for RF).
- Best classical model saved to `assets/models/stage2_classical.joblib`.

#### Stage 3: `MLPClassifierModel` (Lightweight Deep Learning)
- Trained on the same 81-dim feature vector via `scikit-learn`:
  - `Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, learning_rate_init=1e-3, max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=42))])`
- **Why `sklearn` MLP over PyTorch at runtime:** Zero multi-hundred-MB runtime dependency for teammates' laptops, sub-0.5 ms CPU inference per frame, and clean `joblib` serialization (`assets/models/stage3_mlp.joblib`).

> **Confidence Thresholding:** For Stage 2 & Stage 3, if `max(proba) < 0.70`, override predicted label to `"neutral"` so uncertain transitional poses never trigger false audio.

### 4.4 Temporal Stabilizer State Machine (`src/hand_gesture/stabilizer.py`)
Prevents flicker and audio spam:
- **Sliding Window:** Stores `(timestamp, label, confidence)` entries over the last **`0.35s`** (`window_sec = 0.35`, minimum `5` valid frames).
- **Confirmation Condition:** A candidate gesture `G != "neutral"` is confirmed when:
  1. At least `80%` of frames in the `0.35s` window agree on `G`, AND
  2. Mean confidence for `G` in the window `>= 0.70`.
- **State-Change Trigger & Reset:**
  - Track `last_triggered_gesture: str | None` and `last_trigger_time: float`.
  - When `G` stabilizes and `G != last_triggered_gesture`: trigger `G`, update `last_triggered_gesture = G`, `last_trigger_time = now`.
  - To re-trigger the **same** gesture `G` again, the user must first leave `G` (show `neutral`, no hand, or another gesture continuously for `reset_sec = 0.40s` so `last_triggered_gesture` clears to `None`) **and** satisfy `cooldown_sec = 2.5s` since the last audio playback.
  - Exposes `stability_progress` (`0.0` to `1.0`) for the HUD hold-to-confirm progress bar.

### 4.5 Pre-Generated Async Audio Engine (`scripts/generate_audio.py` & `src/hand_gesture/audio.py`)
- **Offline Generation (`scripts/generate_audio.py`):**
  - Uses **`supertonic==1.3.1`** (`SupertonicTTS(model="supertonic-3", auto_download=True)`), voice style `"F1"`, `lang="id"`, `total_steps=8`, `speed=1.0`.
  - Post-processes each clip with a `10ms` fade-in/out and `150ms` trailing silence margin, saving 44.1 kHz mono WAVs to:
    - `assets/audio/jempol.wav` (`"Jempol."`)
    - `assets/audio/telapak_terbuka.wav` (`"Telapak terbuka."`)
    - `assets/audio/mengepal.wav` (`"Mengepal."`)
    - `assets/audio/ok.wav` (`"Oke."`)
  - These 4 `.wav` files are committed to the repo so teammates do **not** need to install `supertonic` or download 400 MB TTS weights just to run the webcam app.
- **Runtime Playback (`src/hand_gesture/audio.py`):**
  - Preloads all 4 WAV buffers into RAM at startup via `soundfile.read`.
  - Spawns a single daemon worker thread consuming from a latest-wins queue (`queue.Queue(maxsize=1)` — if a new gesture triggers while the previous clip is playing, calls `sd.stop()` and immediately plays the newest gesture).
  - Supports mute toggle (`M` key) and exposes `currently_playing: str | None` for HUD indicator.

### 4.6 OpenCV HUD & Controls (`src/hand_gesture/hud.py` & `app.py`)
- **Frame Display:** Horizontal flip (`mirror=True` default) so movement feels natural on webcam; draws MediaPipe 21 green bone connections & red joint dots (matching the reference slide), plus optional landmark IDs `0–20` next to joints.
- **HUD Elements (dark translucent overlay panels):**
  - Top-left: Active Gesture Name (`JEMPOL`, `TELAPAK TERBUKA`, `MENGEPAL`, `OKE`, `NEUTRAL`), Confidence bar (`0–100%`), Hold-to-Confirm progress bar (`0–100%`).
  - Top-right: Active Classifier Stage (`[1] Rule-Based`, `[2] Classical ML`, `[3] MLP Neural Net`), FPS counter, Handedness (`Right` / `Left`), Audio status (`PLAYING: OKE` / `MUTED` / `READY`).
  - Bottom bar: Compact hotkey legend (`[1/2/3] Model  [L] Indices  [M] Mute  [F] Mirror  [Q] Quit`).

---

## 5. Dataset Collection & Evaluation Protocol

### 5.1 Multi-Person Dataset Schema (`data/landmarks_dataset.csv`)
Instead of storing thousands of heavy raw images, `scripts/collect_data.py` extracts and appends landmark rows directly:
- Columns: `timestamp, person_id, session_id, handedness, label, x0, y0, z0, ..., x20, y20, z20` (`68` columns total).
- Interactive OpenCV capture tool:
  - Prompts for `--person <name>` (e.g., `benny`, `anggota2`, ..., `anggota5`).
  - Keys `1–5` select active label (`1: jempol`, `2: telapak_terbuka`, `3: mengepal`, `4: ok`, `5: neutral`).
  - `SPACE` toggles burst recording (records at ~10 samples/sec with live per-class sample counters on screen so we don't store 300 identical static frames).

### 5.2 Collection Diversity Guidelines (All 5 Teammates)
- **Target Volume:** **150 samples per class per person** × 5 teammates × 5 classes = **3,750 labeled frames** total (~2–3 minutes of recording per teammate).
- **Mandatory Variations per Class:**
  - Both Left and Right hands
  - 3 camera distances (close ~35 cm, medium ~60 cm, far ~90 cm)
  - Wrist roll/tilt rotations (`±25°`) and slight pitch/yaw variations
  - Varying lighting (bright room, warm indoor, side-lit) and backgrounds
  - For `neutral`: open relaxed hand, 1-finger pointing, 2-finger peace sign, transition motions between gestures.

### 5.3 Anti-Leakage Evaluation & Reporting (`scripts/train_and_evaluate.py`)
- **Primary Benchmark:** **Leave-One-Person-Out (LOPO) 5-Fold Group Cross-Validation** (`GroupKFold(n_splits=5)` grouped by `person_id`), ensuring models are always tested on an **unseen person's hands, lighting, and webcam**.
- **Metrics Reported Across Stage 1, Stage 2 (SVM & RF), and Stage 3 (MLP):**
  - Overall LOPO Accuracy (`mean ± std`)
  - Macro-F1 Score
  - Per-class Precision / Recall / F1 (paying special attention to `ok` vs `telapak_terbuka` and `jempol` vs `mengepal`)
  - Mean CPU Inference Latency (`ms / frame` excluding MediaPipe)
- **Auto-Generated Report Artifacts in `reports/`:**
  - `reports/benchmark_summary.json` & `reports/benchmark_summary.md`
  - `reports/accuracy_comparison.png` (bar chart comparing Stage 1 → Stage 2 → Stage 3 for presentation slides)
  - `reports/confusion_matrix_stage1.png`, `reports/confusion_matrix_stage2.png`, `reports/confusion_matrix_stage3.png`

---

## 6. Repository Structure & Dependencies

### 6.1 Directory Layout

```text
Proyek Akhir - Hand Gesture/
├── .gitignore
├── pyproject.toml
├── README.md
├── Tugas Proyek.pdf
├── docs/
│   └── PRD.md
├── assets/
│   ├── audio/
│   │   ├── jempol.wav
│   │   ├── telapak_terbuka.wav
│   │   ├── mengepal.wav
│   │   └── ok.wav
│   └── models/
│       ├── hand_landmarker.task        # gitignored, fetched via download_model.py
│       ├── stage2_classical.joblib     # trained Stage 2 model
│       └── stage3_mlp.joblib           # trained Stage 3 model
├── data/
│   └── landmarks_dataset.csv           # collected 5-person landmark dataset
├── reports/
│   ├── benchmark_summary.md
│   ├── accuracy_comparison.png
│   └── confusion_matrix_*.png
├── scripts/
│   ├── download_model.py
│   ├── generate_audio.py
│   ├── collect_data.py
│   └── train_and_evaluate.py
├── src/
│   └── hand_gesture/
│       ├── __init__.py
│       ├── config.py
│       ├── detector.py
│       ├── features.py
│       ├── stabilizer.py
│       ├── audio.py
│       ├── hud.py
│       ├── app.py
│       └── classifiers/
│           ├── __init__.py
│           ├── base.py
│           ├── rule_based.py
│           ├── classical_ml.py
│           └── mlp_model.py
└── tests/
    ├── test_features.py
    ├── test_rule_based.py
    ├── test_stabilizer.py
    └── test_classifiers.py
```

*(Note: Once Phase 1 starts or after approval, `tts_comparison/` can be archived or removed since `assets/audio/` holds the production clips.)*

### 6.2 Dependencies (`pyproject.toml`, Python `>=3.11,<3.13`)
- **Core Runtime & Training:**
  - `mediapipe>=1.2.3` (verified `1.2.3` Windows `win_amd64` wheel)
  - `opencv-python>=4.10` (note: verified `5.1.0.95` on PyPI, pin compatible `>=4.10,<6`)
  - `numpy>=2.0`
  - `scikit-learn>=1.6` (verified `1.9.1`, requires `>=3.11`)
  - `joblib>=1.4`
  - `sounddevice>=0.5` (verified `0.5.6`)
  - `soundfile>=0.13` (verified `0.14.0`)
  - `matplotlib>=3.9` (verified `3.11.2`)
  - `seaborn>=0.13` (verified `0.13.2`)
- **Dev & Test (`[dependency-groups] dev`):**
  - `pytest>=8.0` (verified `9.2.0`)
- **Optional Audio Generator Extra (`[project.optional-dependencies] audio-gen`):**
  - `supertonic>=1.3.1` (only needed when regenerating `assets/audio/*.wav`)

*(Note on `numpy`: `numpy 2.5.5` on PyPI requires `>=3.12`, whereas Python 3.11 works cleanly with `numpy>=2.0,<2.5` — `uv` resolves this automatically when `requires-python = ">=3.11,<3.13"`.)*

---

## 7. Phased Implementation Plan

| Phase | Scope & Deliverables | Verification Criteria |
| :--- | :--- | :--- |
| **Phase 1: Project Scaffold & Assets** | • Create `pyproject.toml`, `.gitignore`, package skeleton `src/hand_gesture/`<br>• `uv sync` Python 3.11/3.12 venv<br>• Implement `scripts/download_model.py` to fetch `hand_landmarker.task`<br>• Implement `scripts/generate_audio.py` using Supertonic 3 `F1` to produce the 4 ultra-short WAV files in `assets/audio/` | • `uv sync` exits 0<br>• `hand_landmarker.task` exists & loads without error<br>• All 4 `.wav` files exist, 44.1 kHz, non-silent (`RMS > 0.01`), and verified intelligible via audio check |
| **Phase 2: Vision Pipeline, Features & Baseline** | • Implement `config.py`, `detector.py` (MediaPipe Tasks `VIDEO` mode), `features.py` (81-dim extraction), and `classifiers/rule_based.py`<br>• Write unit tests `tests/test_features.py` and `tests/test_rule_based.py` | • `pytest tests/test_features.py tests/test_rule_based.py` passes 100% (verifying translation, scale, and Left/Right mirror invariance on synthetic 21-landmark skeletons) |
| **Phase 3: Stabilizer, Async Audio & Live App (MVP)** | • Implement `stabilizer.py`, `audio.py`, `hud.py`, and `app.py`<br>• Write `tests/test_stabilizer.py`<br>• First runnable live webcam MVP using Stage 1 Rule-Based classifier | • `pytest` passes all stabilizer state-machine tests (hold-to-confirm, neutral reset, cooldown)<br>• Live webcam runs `>=25 FPS` on laptop CPU; all 4 gestures trigger distinct audio cleanly without freezing |
| **Phase 4: Multi-Person Dataset Collection** | • Implement `scripts/collect_data.py` with live landmark preview, sample counters, and burst capture<br>• Collect balanced dataset across all 5 teammates (`data/landmarks_dataset.csv`) | • Dataset validates: zero NaNs, 68 columns, all 5 classes balanced across all `person_id` contributors |
| **Phase 5: Stage 2 & Stage 3 Training & Evaluation** | • Implement `classifiers/classical_ml.py`, `classifiers/mlp_model.py`, and `scripts/train_and_evaluate.py`<br>• Run 5-fold LOPO CV across Stage 1, Stage 2 (SVM & RF), Stage 3 (MLP)<br>• Save trained `.joblib` artifacts and generate `reports/` plots & tables | • `train_and_evaluate.py` completes cleanly<br>• Stage 2 & Stage 3 beat Stage 1 baseline on LOPO Accuracy & Macro-F1<br>• Confusion matrices & comparison chart PNGs generated in `reports/` |
| **Phase 6: Final Integration, QA & Presentation Prep** | • Wire default model to highest-accuracy winner in `app.py` with `1`/`2`/`3` live switching<br>• Add `tests/test_classifiers.py` (load, inference shape, latency smoke test)<br>• Stress-test lighting, angles, both hands, and classroom speaker audio | • Full `pytest` suite green<br>• Live demo checklist passes across all 4 gestures on at least 2 teammates' laptops |

---

## 8. 5-Person Team Division

| Member | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Member 1** | Vision & HUD Frontend | `detector.py`, `hud.py`, webcam loop & landmark index `0–20` overlay |
| **Member 2** | Feature Engineering & Dataset Tooling | `features.py` (81-dim normalizer), `scripts/collect_data.py`, dataset QA |
| **Member 3** | Classifiers & Benchmarking | `rule_based.py`, `classical_ml.py`, `mlp_model.py`, `train_and_evaluate.py`, `reports/` charts |
| **Member 4** | Temporal Logic & Audio Feedback | `stabilizer.py`, `audio.py`, `scripts/generate_audio.py`, Supertonic 3 `.wav` assets |
| **Member 5** | Integration, Testing & Presentation | `app.py`, `tests/`, multi-person data coordination, classroom demo QA & slide deck |

---

## 9. Testing, Risks & Mitigations

### 9.1 Automated Test Suite (`pytest`)
- `test_features.py`: Verifies translation invariance (shifting all landmarks by `(+0.3, -0.2)` yields identical features), scale invariance (scaling coordinates around wrist yields identical features), and mirror invariance (flipping x + `"Left"` vs `"Right"` yields identical canonical features).
- `test_rule_based.py`: Verifies canonical synthetic skeletons for `jempol`, `telapak_terbuka`, `mengepal`, `ok`, and `neutral`.
- `test_stabilizer.py`: Verifies 0.35s hold confirmation, rejection of noisy single-frame blips, no repeat spam while held, reset after 0.40s `neutral`/no-hand, and 2.5s cooldown enforcement.
- `test_classifiers.py`: Verifies Stage 2 and Stage 3 `.joblib` loading, probability normalization, confidence thresholding to `neutral`, and latency `< 5 ms/sample`.

### 9.2 Key Technical Risks & Mitigations
1. **`OK` vs `Telapak Terbuka` confusion:** Mitigated by explicit `d(4, 8)` fingertip spread feature + dedicated `ok` angles in the 81-dim vector and balanced multi-angle training samples.
2. **Backlighting / Low-light webcam noise:** Mitigated by MediaPipe confidence thresholds (`0.6`), collecting training data in varied lighting, and testing in the target classroom beforehand.
3. **Webcam index mismatch across laptops (`0` vs `1`):** Expose `--camera <int>` CLI flag (default `0`) and helpful error message if camera fails to open.
4. **Windows audio device first-play clipping:** Pad `150ms` silence at the start/end of each pre-generated `.wav` file (verified during our TTS testing) so speakers never clip the first syllable.
5. **Git & Workspace Hygiene:** `.gitignore` excludes `.venv/`, `__pycache__/`, `tts_comparison/`, `.env*`, and large raw temporary artifacts while keeping source code, `assets/audio/*.wav`, trained lightweight `.joblib` models, and `reports/`. All commits stay local until explicitly approved.
