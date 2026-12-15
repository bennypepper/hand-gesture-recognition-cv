# Benchmark Summary — Progressive 3-Stage Gesture Recognition

- **Dataset Size:** 7440 samples across 8 person(s)
- **Validation Protocol:** GroupKFold(n_splits=5) grouped by person_id
- **Stage 2 Selected Winner:** RBF SVM

## Overall Model Comparison

| Model | LOPO Accuracy (mean ± std) | Macro-F1 (mean ± std) | Latency (ms/frame) |
| :--- | :---: | :---: | :---: |
| Stage 1: Rule-Based | 81.26% ± 4.98% | 81.01% ± 4.94% | 0.024 ms |
| Stage 2A: RBF SVM | 89.82% ± 11.27% | 89.87% ± 11.14% | 0.648 ms |
| Stage 2B: Random Forest | 86.94% ± 13.86% | 87.06% ± 13.65% | 13.354 ms |
| Stage 3: MLP Neural Net | 92.01% ± 8.87% | 91.70% ± 9.28% | 0.470 ms |

## Per-Class F1 Scores

| Model | jempol | telapak_terbuka | mengepal | ok | neutral |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1: Rule-Based | 85.5% | 87.7% | 74.1% | 96.7% | 66.5% |
| Stage 2A: RBF SVM | 93.5% | 94.7% | 92.0% | 95.4% | 87.6% |
| Stage 2B: Random Forest | 94.0% | 93.8% | 87.6% | 96.0% | 81.9% |
| Stage 3: MLP Neural Net | 93.4% | 93.1% | 94.5% | 96.4% | 93.5% |
