# PPT Data Dossier — Hand Gesture Recognition (Topic 3)

**Purpose:** Self-contained reference dossier for our **16-slide presentation (`Hand_Gesture_Recognition_Laporan_16_Slide.pptx`)** (which serves as the project report per lecturer guidance) followed by a **live webcam demo**. Every number, metric, hyperparameter, confusion matrix, and file path below comes directly from actual project runs (`reports/benchmark_summary.json`) and verified artifacts.

**Repository URL:** `https://github.com/bennypepper/hand-gesture-recognition-cv` (branch `main`, public)

---

## 1. Project Overview & Course Requirements

- **Course:** Computer Vision 2026 (Semester 7 — Final Project)
- **Topic:** Topik 3 — *Hand Gesture Recognition* (`Tugas Proyek.pdf`)
- **Team Members (4 Members across 8 recording groups — additional sessions recorded for Left-hand, distance, pose, and lighting diversity):**
  - **Benedict Michael Pepper** (`312310007`) — *System Architect & ML*: Arsitektur pipeline (MediaPipe 21-landmark, 81 fitur invariant, HUD & audio Supertonic 3), training 3 stage (`GroupKFold`), dan sesi rekaman tambahan.
  - **Djoel Gemah Ananta Lawotjo** (`312310013`) — *Data (L/R) & Testing*: Akuisisi dataset tangan kanan & kiri (`1,063` frame), uji generalisasi lintas-subjek & stabilitas real-time, serta skenario live demo.
  - **Infinitio Vitacielo Jefferson** (`312310020`) — *Data, QA & Dokumentasi*: Akuisisi dataset gestur, pengujian UX/HUD & respons audio pada berbagai kamera, serta penyusunan dokumentasi & laporan presentasi.
  - **Yudhistira Nalendra Aryadhewa Az-zhafir** (`312310032`) — *Data (L/R) & Error Analysis*: Akuisisi & validasi dataset tangan kanan & kiri (`1,021` frame), kurasi kelas `neutral` anti-false trigger, serta analisis confusion matrix.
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

- **File:** `data/landmarks_dataset.csv` (`4,696,038 bytes` / `4,586.0 KB`, `68` columns, `0` NaN/malformed rows)
- **Total Samples:** **`7,440`** labeled frames across **8 recording groups from 4 team members**
- **Handedness Distribution:** `Right = 3,970` (`53.4%`), `Left = 3,470` (`46.6%`) — near 50:50 Left/Right balance

| Recording Group (`person_id`) | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` | Total | Handedness (`Right` / `Left`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benny` | 210 | 184 | 176 | 160 | 162 | **892** | 892 / 0 |
| `person2` | 163 | 166 | 178 | 170 | 170 | **847** | 847 / 0 |
| `person3` | 167 | 180 | 190 | 170 | 177 | **884** | 884 / 0 |
| `dhewa` | 191 | 199 | 199 | 226 | 206 | **1,021** | 554 / 467 |
| `djoel` | 223 | 211 | 207 | 208 | 214 | **1,063** | 453 / 610 |
| `data4` | 171 | 165 | 159 | 165 | 168 | **828** | 0 / 828 |
| `data5` | 209 | 189 | 174 | 179 | 216 | **967** | 339 / 628 |
| `data6` | 183 | 185 | 175 | 212 | 183 | **938** | 1 / 937 |
| **Total** | **1,517** | **1,479** | **1,458** | **1,490** | **1,496** | **7,440** | **3,970 / 3,470** |

> **Note for Slide Clarity:** Our group consists of **4 members**, and the dataset spans **8 distinct recording groups (`person_id`)** because additional sessions were recorded specifically to balance Left-hand coverage (`46.6%`) and expand camera distance (`palm_scale` down to `0.057`), pose angle, and lighting variation.

---

## 4. Training Logs, Validation Protocol & Model Specs

- **Training Command:** `uv run python scripts/train_and_evaluate.py`
- **Total Benchmark & Training Runtime (Laptop CPU):** **`9m 34s`** (all 5 `GroupKFold` folds across 8 groups + `GridSearchCV` + final full-dataset fit + PNG generation completed with exit code `0`)
- **Validation Protocol:** **5-Fold `GroupKFold(n_splits=5)` grouped by `person_id`** across all 8 recording groups
  - Guarantees **zero consecutive-frame leakage**: every test fold evaluates on held-out recording session/participant groups with their own hands, camera, angles, and room lighting.

### Exported Production Models (Trained on All 7,440 Samples)

| Stage | Exported Artifact | Architecture & Selected Hyperparameters | Training / Model Diagnostics |
| :--- | :--- | :--- | :--- |
| **Stage 1** | *(Built-in)* `RuleBasedClassifier` | Deterministic thresholds on extension ratios, flexion cosines, & `d(4,8)` pinch | No training required; `0.024 ms/frame` |
| **Stage 2** | `assets/models/stage2_classical.joblib` (`625.6 KB`) | **Stage 2 Winner: RBF SVM** (`StandardScaler` + `SVC(kernel='rbf', C=1.0, gamma=0.01, class_weight='balanced', probability=True)`) selected via 3-fold `GridSearchCV` over `C ∈ {1, 10, 50}`, `gamma ∈ {'scale', 0.01, 0.1}` | **`888` total support vectors** across 5 classes (`[192, 240, 165, 127, 164]`) |
| **Stage 2B** | *(Evaluated in CV only)* Random Forest | `RandomForestClassifier` tuned via `GridSearchCV` (`n_estimators ∈ {100, 200}`, `max_depth ∈ {12, 16, None}`) | Outperformed by RBF SVM (`86.94%` vs `89.82%` GroupKFold accuracy) |
| **Stage 3** | `assets/models/stage3_mlp.joblib` (`234.9 KB`) | **Overall Winner: MLP Neural Net** (`StandardScaler` + `MLPClassifier`: `81 → 128 → 64 → 5`, ReLU, Softmax, `alpha=0.001`, `lr=0.001`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`, `max_iter=300`) | **`19,077` trainable parameters**; converged at **epoch 28**; final loss **`0.011545`**; internal val score **`98.92%`** |

---

## 5. Complete 5-Fold `GroupKFold` Evaluation Metrics (7,440 Samples, 8 Groups)

### 5.1 Overall Model Comparison

| Model | GroupKFold Accuracy (mean ± std) | Overall Accuracy (All 7,440) | GroupKFold Macro-F1 (mean ± std) | Overall Macro-F1 | CPU Latency (ms/frame) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Rule-Based** | `81.26% ± 4.98%` | `81.60%` | `81.01% ± 4.94%` | `82.08%` | `0.024 ms` |
| **Stage 2A: RBF SVM** *(Stage 2 Winner)* | `89.82% ± 11.27%` | `92.50%` | `89.87% ± 11.14%` | `92.65%` | `0.648 ms` |
| **Stage 2B: Random Forest** | `86.94% ± 13.86%` | `90.26%` | `87.06% ± 13.65%` | `90.67%` | `13.354 ms` |
| **Stage 3: MLP Neural Net** *(Overall Winner)* | **`92.01% ± 8.87%`** | **`94.15%`** | **`91.70% ± 9.28%`** | **`94.17%`** | **`0.470 ms`** *(Fastest ML)* |

### 5.2 Per-Class Precision, Recall & F1-Score (Aggregated Across All 7,440 Validation Frames)

#### Stage 1: Rule-Based
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `94.64%` | `77.92%` | `85.47%` | 1,517 |
| `telapak_terbuka` | `96.21%` | `80.59%` | `87.71%` | 1,479 |
| `mengepal` | `62.57%` | `90.81%` | `74.09%` | 1,458 |
| `ok` | `99.43%` | `94.09%` | `96.69%` | 1,490 |
| `neutral` | `68.09%` | `64.91%` | `66.46%` | 1,496 |

#### Stage 2A: RBF SVM *(Stage 2 Winner)*
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `96.82%` | `90.31%` | `93.45%` | 1,517 |
| `telapak_terbuka` | `97.63%` | `92.02%` | `94.74%` | 1,479 |
| `mengepal` | `94.70%` | `89.51%` | `92.03%` | 1,458 |
| `ok` | `98.57%` | `92.48%` | `95.43%` | 1,490 |
| `neutral` | `79.14%` | `98.13%` | `87.62%` | 1,496 |

#### Stage 2B: Random Forest
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `99.85%` | `88.86%` | `94.04%` | 1,517 |
| `telapak_terbuka` | `98.51%` | `89.45%` | `93.76%` | 1,479 |
| `mengepal` | `95.77%` | `80.73%` | `87.61%` | 1,458 |
| `ok` | `99.35%` | `92.95%` | `96.05%` | 1,490 |
| `neutral` | `69.77%` | `99.06%` | `81.88%` | 1,496 |

#### Stage 3: MLP Neural Net *(Overall Winner)*
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `jempol` | `95.08%` | `91.69%` | `93.36%` | 1,517 |
| `telapak_terbuka` | `94.56%` | `91.68%` | `93.10%` | 1,479 |
| `mengepal` | `93.85%` | `95.20%` | `94.52%` | 1,458 |
| `ok` | `98.46%` | `94.43%` | `96.40%` | 1,490 |
| `neutral` | `89.48%` | `97.79%` | `93.45%` | 1,496 |

### 5.3 Confusion Matrices (Rows = True Label, Columns = Predicted Label)

#### Stage 1: Rule-Based
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **1,182** | 14 | 273 | 0 | 48 |
| `telapak_terbuka` | 0 | **1,192** | 5 | 2 | 280 |
| `mengepal` | 60 | 1 | **1,324** | 4 | 69 |
| `ok` | 0 | 27 | 3 | **1,402** | 58 |
| `neutral` | 7 | 5 | 511 | 2 | **971** |

#### Stage 2A: RBF SVM
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **1,370** | 14 | 63 | 0 | 70 |
| `telapak_terbuka` | 6 | **1,361** | 0 | 9 | 103 |
| `mengepal` | 34 | 1 | **1,305** | 4 | 114 |
| `ok` | 0 | 12 | 0 | **1,378** | 100 |
| `neutral` | 5 | 6 | 10 | 7 | **1,468** |

#### Stage 2B: Random Forest
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **1,348** | 13 | 43 | 0 | 113 |
| `telapak_terbuka` | 0 | **1,323** | 0 | 5 | 151 |
| `mengepal` | 2 | 1 | **1,177** | 4 | 274 |
| `ok` | 0 | 1 | 0 | **1,385** | 104 |
| `neutral` | 0 | 5 | 9 | 0 | **1,482** |

#### Stage 3: MLP Neural Net
| True \ Pred | `jempol` | `telapak_terbuka` | `mengepal` | `ok` | `neutral` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `jempol` | **1,391** | 14 | 74 | 0 | 38 |
| `telapak_terbuka` | 22 | **1,356** | 3 | 17 | 81 |
| `mengepal` | 35 | 1 | **1,388** | 4 | 30 |
| `ok` | 14 | 45 | 1 | **1,407** | 23 |
| `neutral` | 1 | 18 | 13 | 1 | **1,463** |

### 5.4 Key Analytical Takeaways for Presentation
1. **Textbook Progressive Accuracy (`81.26% → 89.82% → 92.01%`):** Adding balanced Left-hand sessions (`46.6%` Left) unlocked neural network generalization (+10.74 pp over Rule-Based; `94.15%` overall out-of-fold accuracy) while cutting fold variance (`±8.87%` vs `±11.27%` SVM).
2. **Elimination of False Triggers (`neutral` → `mengepal`):** Stage 1 misclassified **`511` `neutral` frames as `mengepal`**. RBF SVM cut that down to **`10`** (`98.1%` `neutral` recall), and MLP cut it to **`13`** (`97.8%` `neutral` recall).
3. **Strong Active Precision & Balanced `neutral` F1:** Every active gesture achieves **`94.7%–98.6%` precision** on RBF SVM and **`93.9%–98.5%` precision** on MLP, while MLP raises `neutral` F1 to **`93.5%`** (`89.5%` precision vs SVM's `79.1%`, because SVM with `min_confidence = 0.70` abstains `387` active frames to `neutral` vs MLP's `172`).
4. **Fastest ML Real-Time CPU Speed:** MLP runs in **`0.470 ms/frame`** (`28%` faster than RBF SVM's `0.648 ms/frame`, and `28×` faster than Random Forest's `13.354 ms/frame`).

---

## 6. Chart Assets, Slide Deck & Automated QA Verification

- **Presentation Deck:** `Hand_Gesture_Recognition_Laporan_16_Slide.pptx` (16 slides, validated 0 XML errors / 0 placeholders, PowerPoint-rendered QA passed)
- **Charts Ready to Embed:**
  - `reports/accuracy_comparison.png` — Side-by-side GroupKFold Accuracy & Macro-F1 bar chart across Stage 1, 2A, 3
  - `reports/confusion_matrix_stage1.png` — Stage 1 Rule-Based confusion matrix
  - `reports/confusion_matrix_stage2.png` — Stage 2A RBF SVM confusion matrix
  - `reports/confusion_matrix_stage3.png` — Stage 3 MLP Neural Net confusion matrix
  - `reports/benchmark_summary.md` & `reports/benchmark_summary.json` — Raw summary tables
- **Automated Test Suite (`uv run pytest -v`):** **`44 / 44` tests passed** (`6.53s`) covering:
  - Feature extraction invariance (translation, scale, Left/Right mirror)
  - Stage 1, 2, 3 classification, confidence thresholding, and `< 5 ms` inference latency
  - Temporal stabilizer debouncing, consensus, reset, and cooldown
  - Async audio preloading & latest-wins preemption
  - OpenCV HUD rendering & HiDPI window/camera cycling
  - Dataset collector session buffer (undo, reset, cancel)
