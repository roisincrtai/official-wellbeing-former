# Wellbeing Former

1. **Prepare the data.** Save a JSON array of records with `id` and `text` under `data/posts/<dataset>/digieire_wellbeing_dataset_<dataset>.json`.
2. **Score the supervision data.** Use frontier LLMs to label relevance, assign a 0–3 score per wellbeing indicator, and mark supporting word spans. Save the labels under `data/annotations/<dataset>/` as `digieire_wellbeing_dataset_<dataset>_<annotator>_annotated.json`.
3. **Train Wellbeing Former.** Install dependencies with `python -m pip install -r requirements.txt`, then run `python train.py --dataset <dataset> --dataset_root data/posts --annotations_root data/annotations --no-prior`.
4. **Evaluate.** Read the held-out validation metrics in `history*.json` under `checkpoints/`.

## Strong-baseline comparison on Irish flood-related discourse

Score assignment counts predictions within one ordinal level of the annotation as agreement. Rationale retrieval reports token-level accuracy, F₁, and recall. A dash indicates an unavailable or inapplicable result.

| Method | Acc@1 | F₁@1 | κ@1 | τ@1 | Token Acc. | Rationale F₁ | Rationale Recall | Interpretable |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| *Lexicon-Based Methods* | | | | | | | | |
| VADER | 0.811 | 0.498 | 0.493 | 0.285 | — | — | — | ✓ |
| AFINN | 0.837 | 0.581 | 0.565 | 0.393 | — | — | — | ✓ |
| Opinion Lexicon | 0.814 | 0.508 | 0.501 | 0.297 | — | — | — | ✓ |
| SentiWordNet | 0.811 | 0.494 | 0.491 | 0.282 | — | — | — | ✓ |
| ANEW / Warriner VAD | 0.826 | 0.552 | 0.536 | 0.359 | — | — | — | ✓ |
| labMT / Hedonometer | 0.814 | 0.506 | 0.500 | 0.296 | — | — | — | ✓ |
| NRC Emotion (EmoLex) | 0.858 | 0.602 | 0.616 | 0.502 | — | — | — | ✓ |
| LIWC | 0.892 | 0.691 | 0.711 | 0.624 | — | — | — | ✓ |
| Empath | 0.833 | 0.553 | 0.546 | 0.392 | — | — | — | ✓ |
| *Neural Language Modeling* | | | | | | | | |
| BiLSTM + Linear | 0.961 ± 0.011 | 0.821 ± 0.023 | 0.899 ± 0.030 | 0.876 ± 0.036 | — | — | — | — |
| BiGRU + Linear | 0.957 ± 0.022 | 0.806 ± 0.052 | 0.886 ± 0.058 | 0.864 ± 0.065 | — | — | — | — |
| TextCNN + Linear | 0.918 ± 0.027 | 0.714 ± 0.069 | 0.778 ± 0.075 | 0.731 ± 0.087 | — | — | — | — |
| BERT + Linear | 0.931 ± 0.011 | 0.766 ± 0.019 | 0.816 ± 0.029 | 0.767 ± 0.037 | — | — | — | — |
| *Selective Rationalization* | | | | | | | | |
| REFER | 0.970 ± 0.002 | 0.845 ± 0.003 | 0.922 ± 0.004 | 0.896 ± 0.005 | 0.693 ± 0.001 | 0.375 ± 0.002 | 0.537 ± 0.004 | ✓ |
| RTP | 0.966 ± 0.022 | 0.852 ± 0.066 | 0.910 ± 0.065 | 0.884 ± 0.081 | 0.693 ± 0.004 | 0.378 ± 0.004 | 0.536 ± 0.009 | ✓ |
| N2R | 0.934 ± 0.046 | 0.775 ± 0.085 | 0.825 ± 0.118 | 0.770 ± 0.156 | 0.666 ± 0.001 | 0.308 ± 0.008 | 0.411 ± 0.005 | ✓ |
| *LLM Rater Baseline* | | | | | | | | |
| ChatGPT-5.6 Sol High | 0.868 | 0.713 | 0.649 | 0.522 | 0.675 | 0.135 | 0.206 | ✓ |
| *Ours* | | | | | | | | |
| **Wellbeing-Former** | **0.982 ± 0.004** | **0.918 ± 0.016** | **0.953 ± 0.013** | **0.946 ± 0.013** | **0.814 ± 0.021** | **0.378 ± 0.006** | 0.494 ± 0.046 | ✓ |
