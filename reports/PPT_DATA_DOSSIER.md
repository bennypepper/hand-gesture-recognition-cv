# PPT Data Dossier — Hand Gesture Recognition (Topic 3)

**Purpose:** Self-contained reference dossier for generating a concise, high-impact **6-slide presentation** (no separate long report required by the lecturer) followed by a **live webcam demo**. Every number, metric, hyperparameter, confusion matrix, and file path below comes directly from actual project runs and verified artifacts.

**Repository URL:** `https://github.com/bennypepper/hand-gesture-recognition-cv` (branch `main`, public)

---

## 1. Project Overview & Course Requirements

- **Course:** Computer Vision 2026 (Semester 7 — Final Project)
- **Topic:** Topik 3 — *Hand Gesture Recognition* (`Tugas Proyek.pdf`)
- **Team Members (4 Members; 5 recording groups `benny`, `dhewa`, `djoel`, `person2`, `person3` — Benedict recorded 2 separate sessions to expand pose/lighting diversity):**
  - **Benedict Michael Pepper** — `312310007`
  - **Djoel Gemah Ananta Lawotjo** — `312310013`
  - **Infinitio Vitacielo Jefferson** — `312310020`
  - **Yudhistira Nalendra Aryadhewa Az-zhafir** — `312310032`
- **Hardware Target:** Standard RGB Webcam + Laptop CPU + Speaker (100% offline live demo)
- **Core Targets:**
  1. Detect **21 hand landmarks** in real time.
  2. Recognize **4 active gestures** (`jempol`, `telapak_terbuka`, `mengepal`, `ok`) + **1 rejection class** (`neutral`) to prevent false triggers.
  3. Trigger **4 distinct voice outputs** asynchronously without freezing video FPS.
  4. Progressively improve classification accuracy across modeling stages (**Rule-Based → Classical ML → Neural Network**) and present empirical validation + live demo.

---

## 2. System Architecture & Technical Stack

### 2.1 End-to-End Runtime Pipeline
1. **Webcam Capture (`src/hand_gesture/app.py`):** OpenCV (`5.1.0`) with Windows DirectShow (`CAP_DSHOW`), Windows HiDPI awareness, aspect-ratio frame fitting (`max 1280×720`), and live camera switching (`C` key).
2. **21-Landmark Detection (`src/hand_gesture/detector.py`):** Google **MediaPipe Tasks API** (`mediapipe.tasks.vision.HandLandmarker`, `RunningMode.VIDEO`, `num_hands=1`, `hand_landmarker.task` 7.82 MB) — zero deprecated `mp.solutions` calls.
3. **Invariant Feature Engineering (`src/hand_gesture/features.py`):** Converts raw `21 × 3` landmarks into an **81-dimensional `float32` vector**:
   - **63 normalized spatial features:** Wrist-centered (`lm[i] - lm[0]`), mirror-normalized for Left/Right handedness (`x *= -1` on Left hand), palm-scale normalized (`||lm[9] - lm[0]||_2 + 1e-6`).
   - **18 geometric invariants:**
     - `5` fingertip-to-wrist normalized distances (`tips [4, 8, 12, 16, 20]`)
     - `5` finger flexion cosine angles (proximal vs distal joint vectors)
     - `4` adjacent fingertip spread distances (`d(4,8)` critical for `ok` vs `telapak_terbuka`, `d(8,12)`, `d(12,16)`, `d(16,20)`)
     - `4` fingertip-to-PIP extension ratios (`index`, `middle`, `ring`, `pinky`)
4. **3-Stage Progressive Classifier (`src/hand_gesture/classifiers/`):** Unified `GestureClassifier` interface with `min_confidence = 0.70` rejection threshold mapping uncertain predictions to `neutral`.
5. **Temporal Stabilizer (`src/hand_gesture/stabilizer.py`):**
   - `0.35s` sliding window (`>= 80%` consensus + `>= 0.70` mean confidence)
   - State-change trigger (speaks once per stabilized gesture)
   - `0.40s` `neutral`/no-hand reset window + `2.5s` per-gesture cooldown
6. **Offline Async Audio Engine (`src/hand_gesture/audio.py` & `assets/audio/`):**
   - Pre-generated offline using **Supertonic 3** (`Supertone/supertonic-3`, `F1` female voice, `lang="id"`, `total_steps=8`, `speed=1.0`, `44.1 kHz` mono PCM WAV with `10 ms` anti-click fade and `150 ms` start/end padding).
   - Played via background daemon thread (`sounddevice` + `soundfile`) with latest-event preemption:
     - `jempol.wav` — *"Jempol."* (`1.69 s`, `145.9 KB`)
     - `telapak_terbuka.wav` — *"Telapak terbuka."* (`2.04 s`, `175.9 KB`)
     - `mengepal.wav` — *"Mengepal."* (`1.76 s`, `151.9 KB`)
     - `ok.wav` — *"Oke."* (`1.69 s`, `145.9 KB`)
7. **OpenCV HUD & Launcher (`src/hand_gesture/hud.py`, `run.bat`):**
   - Translucent status panels, green skeleton + red joint dots, toggleable landmark indices `0–20` (`L`), color-coded **`ACTIVE MODEL`** pill + window title indicator, live model switching (`1` / `2` / `3`), mute (`M`), mirror (`F`), camera switch (`C`), and 1-click `run.bat` Windows launcher.

---

## 3. Dataset Summary (`data/landmarks_dataset.csv`)

- **File:** `data/landmarks_dataset.csv` (`2,974,829 bytes` / `2,905.1 KB`, `68` columns, `0` NaN/malformed rows)
- **Total Samples:** **`4,707`** labeled frames across **5 recording groups from 4 team members** (Benedict recorded 2 separate sessions under different conditions to increase dataset diversity; `person2` and `person3` cover Infinitio and Benedict's extra session)
- **Handedness Distribution:** `Right = 3,630` (`77.1%`), `Left = 1,077` (`22.9%`)

| Recording Group (`person_id`) | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` | Total | Handedness (`Right` / `Left`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benny` | 210 | 184 | 176 | 160 | 162 | **892** | 892 / 0 |
| `person2` | 163 | 166 | 178 | 170 | 170 | **847** | 847 / 0 |
| `person3` | 167 | 180 | 190 | 170 | 177 | **884** | 884 / 0 |
| `dhewa` | 191 | 199 | 199 | 226 | 206 | **1,021** | 554 / 467 |
| `djoel` | 223 | 211 | 207 | 208 | 214 | **1,063** | 453 / 610 |
| **Total** | **954** | **940** | **950** | **934** | **929** | **4,707** | **3,630 / 1,077** |

> **Note for Slide Clarity:** Our group consists of **4 members**, and the dataset is split into **5 distinct recording groups (`person_id`)** because Benedict recorded twice across separate sessions to make the dataset richer and more varied in angles/lighting.

---

## 4. Training Logs, Validation Protocol & Model Specs

- **Training Command:** `uv run python scripts/train_and_evaluate.py`
- **Total Benchmark & Training Runtime (Laptop CPU):** **`5m 55s`** (all 5 LOPO folds + GridSearchCV + final full-dataset fit + PNG generation completed with exit code `0`)
- **Validation Protocol:** **5-Fold Leave-One-Group-Out / LOPO (`GroupKFold(n_splits=5)` grouped by `person_id`)**
  - Guarantees **zero consecutive-frame leakage**: every test fold evaluates on a **held-out recording session/participant group** with its own hands, camera, angles, and room lighting.

### Exported Production Models (Trained on All 4,707 Samples)

| Stage | Exported Artifact | Architecture & Selected Hyperparameters | Training / Model Diagnostics |
| :--- | :--- | :--- | :--- |
| **Stage 1** | *(Built-in)* `RuleBasedClassifier` | Deterministic thresholds on extension ratios, flexion cosines, & `d(4,8)` pinch | No training required; `0.023 ms/frame` |
| **Stage 2** | `assets/models/stage2_classical.joblib` (`557.0 KB`) | **Winner: RBF SVM** (`StandardScaler` + `SVC(kernel='rbf', C=1.0, gamma=0.01, class_weight='balanced', probability=True)`) selected via 3-fold `GridSearchCV` over `C ∈ {1, 10, 50}`, `gamma ∈ {'scale', 0.01, 0.1}` | **`790` total support vectors** across 5 classes (`[179, 224, 138, 108, 141]`) |
| **Stage 2B** | *(Evaluated in CV only)* Random Forest | `RandomForestClassifier` tuned via `GridSearchCV` (`n_estimators ∈ {100, 200}`, `max_depth ∈ {12, 16, None}`) | Outperformed by RBF SVM (`83.66%` vs `89.55%` LOPO accuracy) |
| **Stage 3** | `assets/models/stage3_mlp.joblib` (`235.2 KB`) | **MLP Neural Net** (`StandardScaler` + `MLPClassifier`: `81 → 128 → 64 → 5`, ReLU, Softmax, `alpha=0.001`, `lr=0.001`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`, `max_iter=300`) | **`19,077` trainable parameters**; converged at **epoch 38**; final loss **`0.012086`**; internal val score **`99.72%`** |

---

## 5. Complete 5-Fold LOPO Evaluation Metrics

### 5.1 Overall Model Comparison

| Model | LOPO Accuracy (mean ± std) | Overall Accuracy (All 4,707) | LOPO Macro-F1 (mean ± std) | Overall Macro-F1 | CPU Latency (ms/frame) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Rule-Based** | `83.56% ± 7.69%` | `83.26%` | `83.04% ± 8.30%` | `83.70%` | `0.023 ms` |
| **Stage 2A: RBF SVM** *(Highest Accuracy)* | **`89.55% ± 11.13%`** | **`88.68%`** | **`89.52% ± 11.09%`** | **`88.99%`** | `0.648 ms` |
| **Stage 2B: Random Forest** | `83.66% ± 15.46%` | `82.30%` | `83.99% ± 15.03%` | `83.35%` | `10.018 ms` |
| **Stage 3: MLP Neural Net** | `88.93% ± 11.45%` | `87.91%` | `88.70% ± 11.67%` | `88.01%` | **`0.448 ms`** *(Fastest ML)* |

### 5.2 Per-Class Precision, Recall & F1-Score (Aggregated Across All 5 LOPO Folds)

#### Stage 1: Rule-Based
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `92.05%` | `77.67%` | `84.25%` | 954 |
| `telapak_terbuka` | `94.96%` | `80.21%` | `86.97%` | 940 |
| `mengepal` | `70.97%` | `86.21%` | `77.85%` | 950 |
| `ok` | `99.30%` | `91.76%` | `95.38%` | 934 |
| `neutral` | `68.56%` | `80.52%` | `74.06%` | 929 |

#### Stage 2A: RBF SVM *(Winner)*
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `94.83%` | `86.58%` | `90.52%` | 954 |
| `telapak_terbuka` | `96.84%` | `88.09%` | `92.26%` | 940 |
| `mengepal` | `92.23%` | `81.26%` | `86.40%` | 950 |
| `ok` | `98.46%` | `88.97%` | `93.48%` | 934 |
| `neutral` | `70.54%` | `98.71%` | `82.28%` | 929 |

#### Stage 2B: Random Forest
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `99.12%` | `82.81%` | `90.23%` | 954 |
| `telapak_terbuka` | `97.21%` | `74.26%` | `84.20%` | 940 |
| `mengepal` | `92.73%` | `67.16%` | `77.90%` | 950 |
| `ok` | `98.93%` | `89.08%` | `93.75%` | 934 |
| `neutral` | `55.08%` | `98.60%` | `70.68%` | 929 |

#### Stage 3: MLP Neural Net
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `90.31%` | `85.01%` | `87.58%` | 954 |
| `telapak_terbuka` | `92.71%` | `78.51%` | `85.02%` | 940 |
| `mengepal` | `90.17%` | `88.84%` | `89.50%` | 950 |
| `ok` | `97.04%` | `91.22%` | `94.04%` | 934 |
| `neutral` | `74.48%` | `96.12%` | `83.93%` | 929 |

### 5.3 Confusion Matrices (Rows = True Label, Columns = Predicted Label)

#### Stage 1: Rule-Based
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **741** | 13 | 159 | 0 | 41 |
| `telapak_terbuka` | 0 | **754** | 4 | 2 | 180 |
| `mengepal` | 59 | 0 | **819** | 4 | 68 |
| `ok` | 0 | 22 | 1 | **857** | 54 |
| `neutral` | 5 | 5 | 171 | 0 | **748** |

#### Stage 2A: RBF SVM
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **826** | 13 | 61 | 0 | 54 |
| `telapak_terbuka` | 3 | **828** | 0 | 8 | 101 |
| `mengepal` | 41 | 0 | **772** | 4 | 133 |
| `ok` | 0 | 8 | 0 | **831** | 95 |
| `neutral` | 1 | 6 | 4 | 1 | **917** |

#### Stage 2B: Random Forest
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **790** | 13 | 42 | 0 | 109 |
| `telapak_terbuka` | 0 | **698** | 0 | 5 | 237 |
| `mengepal` | 7 | 0 | **638** | 4 | 301 |
| `ok` | 0 | 2 | 0 | **832** | 100 |
| `neutral` | 0 | 5 | 8 | 0 | **916** |

#### Stage 3: MLP Neural Net
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **811** | 13 | 76 | 0 | 54 |
| `telapak_terbuka` | 29 | **738** | 1 | 18 | 154 |
| `mengepal` | 33 | 0 | **844** | 4 | 69 |
| `ok` | 14 | 38 | 1 | **852** | 29 |
| `neutral` | 11 | 7 | 14 | 4 | **893** |

### 5.4 Key Analytical Takeaways for Presentation
1. **Clear Progression (+5.99 pp GroupKFold Accuracy):** Moving from Stage 1 Rule-Based (`83.56%`) to Stage 2A RBF SVM (`89.55%`) and Stage 3 MLP (`88.93%`) substantially improves generalization across held-out session/person groups.
2. **Elimination of False Triggers (`neutral` → `mengepal`):** Stage 1 misclassified **`171` `neutral` frames as `mengepal`** (`neutral` precision only `68.6%`). RBF SVM cut that down to just **`4`** (`98.7%` `neutral` recall), and MLP cut it to **`14`** (`96.1%` `neutral` recall).
3. **Strong Active-Gesture Precision:** Every active class achieves **`90.3%–98.5%` precision** on RBF SVM and **`90.2%–97.0%` precision** on MLP, meaning when a gesture fires, it almost never triggers the wrong voice clip.
4. **Real-Time CPU Speed:** Both ML winners run in **sub-millisecond latency** (`0.648 ms` SVM, `0.448 ms` MLP), keeping the webcam loop at smooth real-time FPS without a GPU.

---

## 6. Chart Assets & Automated QA Verification

- **Charts Ready to Embed in Slides:**
  - `reports/accuracy_comparison.png` — Side-by-side LOPO Accuracy & Macro-F1 bar chart across Stage 1, 2A, 2B, 3
  - `reports/confusion_matrix_stage1.png` — Stage 1 Rule-Based confusion matrix
  - `reports/confusion_matrix_stage2.png` — Stage 2A RBF SVM confusion matrix
  - `reports/confusion_matrix_stage3.png` — Stage 3 MLP Neural Net confusion matrix
  - `reports/benchmark_summary.md` & `reports/benchmark_summary.json` — Raw summary tables
- **Automated Test Suite (`uv run pytest -v`):** **`44 / 44` tests passed** (`7.31s`) covering:
  - Feature extraction invariance (translation, scale, Left/Right mirror)
  - Stage 1, 2, 3 classification, confidence thresholding, and `< 5 ms` inference latency
  - Temporal stabilizer debouncing, consensus, reset, and cooldown
  - Async audio preloading & latest-wins preemption
  - OpenCV HUD rendering & HiDPI window/camera cycling
  - Dataset collector session buffer (undo, reset, cancel)

---

## 7. Minimalist 6-Slide PPT Blueprint (Followed by Live Demo)

1. **Slide 1 — Title & Team:** *Topik 3: Real-Time 21-Landmark Hand Gesture Recognition with Voice Feedback* | Course: Computer Vision 2026 | Team: Benedict Michael Pepper (`312310007`), Djoel Gemah Ananta Lawotjo (`312310013`), Infinitio Vitacielo Jefferson (`312310020`), Yudhistira Nalendra Aryadhewa Az-zhafir (`312310032`).
2. **Slide 2 — System Pipeline:** Visual flow (`RGB Webcam → MediaPipe 21 Landmarks → 81 Invariant Features → Stage 1/2/3 Classifier → 0.35s Stabilizer → Async Supertonic 3 Audio`).
3. **Slide 3 — Dataset & Evaluation Protocol:** 4 team members across 5 recording groups (Benedict recorded 2 sessions for wider diversity), `4,707` frames across 5 classes (`jempol`, `telapak_terbuka`, `mengepal`, `ok`, `neutral`), Left & Right hands, **5-Fold `GroupKFold` (Leave-One-Group-Out)** anti-leakage protocol.
4. **Slide 4 — Progressive Model Benchmark (Result):** Embed `reports/accuracy_comparison.png` + summary table (`83.56%` Rule-Based → `89.55%` RBF SVM / `88.93%` MLP; `< 0.65 ms/frame`).
5. **Slide 5 — Error Analysis (Confusion Matrix):** Embed `reports/confusion_matrix_stage1.png` alongside `reports/confusion_matrix_stage2.png` (and/or `stage3.png`) highlighting `neutral→mengepal` errors dropping from `171` to `4` (SVM) / `14` (MLP).
6. **Slide 6 — Conclusion & Live Demo:** Key takeaway (sub-millisecond CPU inference + 89.55% held-out accuracy across 5 recording groups) → **Switch to Live Demo (`.\run.bat`)**:
   - Press `L` to display 21 numbered landmarks (`0–20`)
   - Demonstrate all 4 voiced gestures (*"Jempol."*, *"Telapak terbuka."*, *"Mengepal."*, *"Oke."*) + silent `neutral`
   - Press `1` / `2` / `3` live to show Rule-Based vs RBF SVM vs MLP in action
