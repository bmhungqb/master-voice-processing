# CopyNE Evaluation Results (ours)

Checkpoint: released `avg.model` (`conf/copyne-conformer.yaml`, `multi_char.vocab`, `CopyNE†` 12-layer Conformer, beam 10, seed 1).

## 1. Core Demo — AISHELL-1 `test-ne` (2,244 utts, 3,082 entity mentions, 1,186 NEs)

| Mode | Dict size | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts | Speed (sents/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ctc_greedy_search | 1186 | 6.69 | 10.45 | 76.9 | 18 | 18 | 155.03 |
| attention_nodict | 1 | 8.69 | 18.61 | 65.02 | 22 | 22 | 26.16 |
| attention | 1186 | 5.21 | 6.47 | 84.3 | 48 | 46 | 26.67 |
| copy_attention | 1186 | 4.66 | 2.5 | 94.52 | 131 | 128 | 24.33 |

Author-reported ACL 2024 `CopyNE†` CER on AISHELL-NE Test: `5.05%` (6-layer CopyNE CER: `6.92%`, NE-CER: `4.21%`).

## 2. Core Demo — Full AISHELL-1 `test_addne` (7,176 utts: 2,376 with `ne_lst` [3,393 mentions incl. 311 1-char NEs] + 4,800 without NEs)

| Mode | CER (%) | NE-utt CER (%) | NonNE-utt CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA non-NE utts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ctc_greedy_search | 5.07 | 6.67 | 4.18 | 10.36 | 78.34 | 20 | 1 |
| attention_nodict | 5.39 | 8.54 | 3.64 | 18.31 | 67.37 | 25 | 2 |
| attention | 4.39 | 5.26 | 3.9 | 6.56 | 84.85 | 94 | 39 |
| copy_attention | 4.72 | 4.77 | 4.7 | 2.73 | 94.11 | 369 | 220 |

Author-reported ACL 2024 `CopyNE†` CER on AISHELL Test: `5.03%` (6-layer CopyNE CER: `6.35%`).

## 3. Copy Confidence Threshold `gamma` Sweep (`test-ne`, `copy_attention`)

| gamma | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 8.69 | 3.76 | 94.68 | 735 | 630 |
| 0.5 | 6.89 | 2.97 | 95.33 | 498 | 457 |
| 0.7 | 5.38 | 2.37 | 95.68 | 260 | 250 |
| 0.9 | 4.66 | 2.5 | 94.52 | 131 | 128 |
| 0.99 | 4.48 | 3.23 | 92.31 | 63 | 61 |

## 4. Dictionary Size & OOD Sweep (`test-ne`, `copy_attention`, `gamma=0.9`)

| Scale | Dict size | OOD (%) | Distractors | CER (%) | NE-CER (%) | NE Exact (%) | FA count | FA utts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x0.85 | 1008 | 15.01 | 0 | 4.79 | 3.3 | 93.02 | 138 | 135 |
| x1 | 1186 | 0.0 | 0 | 4.66 | 2.5 | 94.52 | 131 | 128 |
| x2 | 2372 | 0.0 | 1186 | 5.4 | 2.9 | 93.96 | 196 | 189 |
| x4 | 4744 | 0.0 | 3558 | 6.08 | 3.71 | 92.28 | 261 | 248 |

