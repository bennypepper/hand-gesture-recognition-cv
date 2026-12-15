# Benchmark Summary — Progressive 3-Stage Gesture Recognition

- **Dataset Size:** 4707 samples across 5 person(s)
- **Validation Protocol:** GroupKFold(n_splits=5) grouped by person_id
- **Stage 2 Selected Winner:** RBF SVM

## Overall Model Comparison

| Model | LOPO Accuracy (mean ± std) | Macro-F1 (mean ± std) | Latency (ms/frame) |
| :--- | :---: | :---: | :---: |
| Stage 1: Rule-Based | 83.56% ± 7.69% | 83.04% ± 8.30% | 0.023 ms |
| Stage 2A: RBF SVM | 89.55% ± 11.13% | 89.52% ± 11.09% | 0.648 ms |
| Stage 2B: Random Forest | 83.66% ± 15.46% | 83.99% ± 15.03% | 10.018 ms |
| Stage 3: MLP Neural Net | 88.93% ± 11.45% | 88.70% ± 11.67% | 0.448 ms |

## Per-Class F1 Scores

| Model | jempol | telapak_terbuka | mengepal | ok | neutral |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1: Rule-Based | 84.3% | 87.0% | 77.9% | 95.4% | 74.1% |
| Stage 2A: RBF SVM | 90.5% | 92.3% | 86.4% | 93.5% | 82.3% |
| Stage 2B: Random Forest | 90.2% | 84.2% | 77.9% | 93.7% | 70.7% |
| Stage 3: MLP Neural Net | 87.6% | 85.0% | 89.5% | 94.0% | 83.9% |
