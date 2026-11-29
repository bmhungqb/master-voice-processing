### Main result, test-clean (list = all rare words + 1000 distractors, seed 0)

| system                                                              |   WER |   B-WER |   U-WER |   FA |   rare hit |
|:--------------------------------------------------------------------|------:|--------:|--------:|-----:|-----------:|
| greedy CTC (no biasing)                                             |  2.07 |    9.43 |    1.17 |   36 |       0.91 |
| CTC-WS default (NeMo, cs=3, ali=0.6)                                |  4.22 |    3.11 |    4.36 | 1482 |       0.97 |
| CTC-WS+ rule guard (cs=2, ali=1.0)                                  |  1.78 |    5.29 |    1.34 |   77 |       0.95 |
| CTC-WS+V v1 verifier (cs=4, ali=1.0, tau=0.5)                       |  1.69 |    4.25 |    1.38 |   98 |       0.96 |
| v4: + CTC full-sum + 4-gram LM + train-clean-100 (tau=0.3)          |  1.59 |    3.54 |    1.35 |   93 |       0.96 |
| **CTC-WS+VR** verify-then-resolve, tau=0.03 (dev: B-WER <= default) |  1.94 |    2.79 |    1.83 |  316 |       0.97 |
| **CTC-WS+VR** verify-then-resolve, tau=0.2 (dev: lowest WER)        |  1.64 |    3.47 |    1.41 |  116 |       0.97 |
| oracle verifier, standard resolution (upper bound)                  |  1.51 |    3.04 |    1.33 |   47 |       0.97 |
| oracle verifier, verify-then-resolve (upper bound)                  |  1.49 |    2.27 |    1.39 |   63 |       0.98 |


### Main result, test-other (list = all rare words + 1000 distractors, seed 0)

| system                                                              |   WER |   B-WER |   U-WER |   FA |   rare hit |
|:--------------------------------------------------------------------|------:|--------:|--------:|-----:|-----------:|
| greedy CTC (no biasing)                                             |  4.24 |   19.59 |    2.49 |   65 |       0.8  |
| CTC-WS default (NeMo, cs=3, ali=0.6)                                |  6.46 |    7.48 |    6.34 | 2039 |       0.93 |
| CTC-WS+ rule guard (cs=2, ali=1.0)                                  |  3.62 |   11.61 |    2.72 |  185 |       0.88 |
| CTC-WS+V v1 verifier (cs=4, ali=1.0, tau=0.5)                       |  3.38 |    9.72 |    2.66 |  166 |       0.9  |
| v4: + CTC full-sum + 4-gram LM + train-clean-100 (tau=0.3)          |  3.31 |    8.82 |    2.68 |  204 |       0.91 |
| **CTC-WS+VR** verify-then-resolve, tau=0.03 (dev: B-WER <= default) |  3.67 |    6.77 |    3.32 |  624 |       0.93 |
| **CTC-WS+VR** verify-then-resolve, tau=0.2 (dev: lowest WER)        |  3.3  |    8.43 |    2.71 |  231 |       0.92 |
| oracle verifier, standard resolution (upper bound)                  |  3.09 |    7.36 |    2.6  |   78 |       0.93 |
| oracle verifier, verify-then-resolve (upper bound)                  |  2.91 |    5.31 |    2.64 |   91 |       0.95 |


## Choice of tau on dev (cross-fitted verifiers: dev-X scored by a model trained without dev-X)

### dev-clean (CTC-WS default: WER 3.46, B-WER 2.00)

|   tau |   WER |   B-WER |   U-WER |   FA |   rare hit |
|------:|------:|--------:|--------:|-----:|-----------:|
|  0.02 |  1.98 |    1.61 |    2.02 |  444 |       0.98 |
|  0.03 |  1.7  |    1.66 |    1.71 |  292 |       0.98 |
|  0.05 |  1.61 |    1.75 |    1.59 |  222 |       0.98 |
|  0.07 |  1.55 |    1.82 |    1.52 |  183 |       0.98 |
|  0.1  |  1.53 |    1.94 |    1.48 |  158 |       0.98 |
|  0.15 |  1.52 |    2.08 |    1.45 |  138 |       0.98 |
|  0.2  |  1.52 |    2.22 |    1.44 |  124 |       0.98 |
|  0.3  |  1.54 |    2.58 |    1.42 |  113 |       0.97 |


### dev-other (CTC-WS default: WER 5.84, B-WER 5.51)

|   tau |   WER |   B-WER |   U-WER |   FA |   rare hit |
|------:|------:|--------:|--------:|-----:|-----------:|
|  0.02 |  4.41 |    5.02 |    4.35 |  927 |       0.95 |
|  0.03 |  4.14 |    5.27 |    4.02 |  743 |       0.95 |
|  0.05 |  3.91 |    5.57 |    3.74 |  574 |       0.94 |
|  0.07 |  3.82 |    5.76 |    3.62 |  499 |       0.94 |
|  0.1  |  3.78 |    6.04 |    3.55 |  436 |       0.94 |
|  0.15 |  3.75 |    6.4  |    3.48 |  366 |       0.94 |
|  0.2  |  3.72 |    6.65 |    3.42 |  325 |       0.93 |
|  0.3  |  3.74 |    7.33 |    3.37 |  290 |       0.93 |


## Robustness: other distractor seeds and list sizes (no re-tuning)

### test-clean

|            |   ('B-WER', 'VR tau=0.03') |   ('B-WER', 'VR tau=0.2') |   ('B-WER', 'default') |   ('WER', 'VR tau=0.03') |   ('WER', 'VR tau=0.2') |   ('WER', 'default') |
|:-----------|---------------------------:|--------------------------:|-----------------------:|-------------------------:|------------------------:|---------------------:|
| (0, 0)     |                       2.76 |                      3.44 |                   3.07 |                     1.91 |                    1.63 |                 4.1  |
| (1000, 0)  |                       2.79 |                      3.47 |                   3.11 |                     1.94 |                    1.64 |                 4.22 |
| (1000, 1)  |                       2.85 |                      3.47 |                   3.11 |                     1.97 |                    1.67 |                 4.15 |
| (1000, 2)  |                       2.81 |                      3.49 |                   3.11 |                     1.98 |                    1.66 |                 4.17 |
| (5000, 0)  |                       3.12 |                      3.71 |                   3.44 |                     2.08 |                    1.73 |                 4.34 |
| (10000, 0) |                       3.37 |                      3.89 |                   3.58 |                     2.2  |                    1.8  |                 4.52 |


### test-other

|            |   ('B-WER', 'VR tau=0.03') |   ('B-WER', 'VR tau=0.2') |   ('B-WER', 'default') |   ('WER', 'VR tau=0.03') |   ('WER', 'VR tau=0.2') |   ('WER', 'default') |
|:-----------|---------------------------:|--------------------------:|-----------------------:|-------------------------:|------------------------:|---------------------:|
| (0, 0)     |                       6.45 |                      8.13 |                   7.2  |                     3.59 |                    3.25 |                 6.36 |
| (1000, 0)  |                       6.77 |                      8.43 |                   7.48 |                     3.67 |                    3.3  |                 6.46 |
| (1000, 1)  |                       6.62 |                      8.32 |                   7.36 |                     3.64 |                    3.27 |                 6.42 |
| (1000, 2)  |                       6.58 |                      8.24 |                   7.44 |                     3.61 |                    3.27 |                 6.4  |
| (5000, 0)  |                       7.14 |                      8.71 |                   7.81 |                     3.88 |                    3.44 |                 6.69 |
| (10000, 0) |                       7.63 |                      9.03 |                   8.17 |                     4.16 |                    3.55 |                 6.92 |


## Component ablation (all on verify-then-resolve candidates, cs=3, ali=0.6)

### test-clean

| features                            |   ('WER', 0.03) |   ('WER', 0.05) |   ('WER', 0.1) |   ('WER', 0.2) |   ('B-WER', 0.03) |   ('B-WER', 0.05) |   ('B-WER', 0.1) |   ('B-WER', 0.2) |
|:------------------------------------|----------------:|----------------:|---------------:|---------------:|------------------:|------------------:|-----------------:|-----------------:|
| v1 features (spotter/greedy scores) |            2.03 |            1.84 |           1.71 |           1.69 |              2.83 |              3.11 |             3.21 |             3.65 |
| + CTC full-sum (v2)                 |            1.94 |            1.76 |           1.67 |           1.66 |              2.9  |              3    |             3.21 |             3.52 |
| + 4-gram LM (v3), dev only          |            2.11 |            1.84 |           1.7  |           1.69 |              2.85 |              2.93 |             3.23 |             3.52 |
| + train-clean-100 (full VR)         |            1.94 |            1.75 |           1.66 |           1.64 |              2.79 |              2.9  |             3.12 |             3.47 |


### test-other

| features                            |   ('WER', 0.03) |   ('WER', 0.05) |   ('WER', 0.1) |   ('WER', 0.2) |   ('B-WER', 0.03) |   ('B-WER', 0.05) |   ('B-WER', 0.1) |   ('B-WER', 0.2) |
|:------------------------------------|----------------:|----------------:|---------------:|---------------:|------------------:|------------------:|-----------------:|-----------------:|
| v1 features (spotter/greedy scores) |            3.93 |            3.55 |           3.38 |           3.34 |              6.86 |              7.08 |             7.78 |             8.62 |
| + CTC full-sum (v2)                 |            3.88 |            3.56 |           3.36 |           3.32 |              6.88 |              7.03 |             7.66 |             8.5  |
| + 4-gram LM (v3), dev only          |            3.73 |            3.47 |           3.32 |           3.29 |              6.84 |              7.16 |             7.57 |             8.41 |
| + train-clean-100 (full VR)         |            3.67 |            3.43 |           3.31 |           3.3  |              6.77 |              7.01 |             7.59 |             8.43 |


## Zero-shot transfer: hybrid FastConformer (CTC head), verifier trained on CTC-large features only

### test-clean

| system         |   WER |   B-WER |   U-WER |   FA |   rare hit |
|:---------------|------:|--------:|--------:|-----:|-----------:|
| greedy         |  2.77 |   11.89 |    1.65 |   44 |       0.88 |
| CTC-WS default |  5.05 |    4.18 |    5.16 | 1649 |       0.96 |
| VR tau=0.03    |  2.45 |    3.59 |    2.31 |  356 |       0.96 |
| VR tau=0.2     |  2.21 |    4.51 |    1.93 |  157 |       0.96 |


### test-other

| system         |   WER |   B-WER |   U-WER |   FA |   rare hit |
|:---------------|------:|--------:|--------:|-----:|-----------:|
| greedy         |  6.26 |   24.67 |    4.16 |   78 |       0.75 |
| CTC-WS default |  8.6  |   10.86 |    8.35 | 2322 |       0.89 |
| VR tau=0.03    |  5.61 |    9.64 |    5.15 |  843 |       0.9  |
| VR tau=0.2     |  5.13 |   11.53 |    4.4  |  305 |       0.88 |


## Paired bootstrap (bootstrap_vr_t0.03.txt; positive = VR better)

```
test-clean greedy                   minus vr_4gram+tr_cs3_ali0.6_t0.03: WER +0.14 [95% CI +0.03, +0.25] | rare-word err +6.68 [+5.99, +7.40]
test-clean default                  minus vr_4gram+tr_cs3_ali0.6_t0.03: WER +2.29 [95% CI +2.14, +2.43] | rare-word err +0.34 [+0.10, +0.58]
test-clean v1_cs4_ali1.0_t0.5       minus vr_4gram+tr_cs3_ali0.6_t0.03: WER -0.25 [95% CI -0.33, -0.17] | rare-word err +1.49 [+1.13, +1.88]
test-clean vr_4gram+tr_cs3_ali0.6_t0.2 minus vr_4gram+tr_cs3_ali0.6_t0.03: WER -0.29 [95% CI -0.36, -0.23] | rare-word err +0.71 [+0.49, +0.95]
test-other greedy                   minus vr_4gram+tr_cs3_ali0.6_t0.03: WER +0.56 [95% CI +0.41, +0.71] | rare-word err +12.85 [+11.90, +13.86]
test-other default                  minus vr_4gram+tr_cs3_ali0.6_t0.03: WER +2.78 [95% CI +2.61, +2.96] | rare-word err +0.72 [+0.31, +1.14]
test-other v1_cs4_ali1.0_t0.5       minus vr_4gram+tr_cs3_ali0.6_t0.03: WER -0.29 [95% CI -0.39, -0.20] | rare-word err +2.99 [+2.45, +3.52]
test-other vr_4gram+tr_cs3_ali0.6_t0.2 minus vr_4gram+tr_cs3_ali0.6_t0.03: WER -0.37 [95% CI -0.47, -0.29] | rare-word err +1.69 [+1.35, +2.04]
```

## Paired bootstrap (bootstrap_vr_t0.2.txt; positive = VR better)

```
test-clean greedy                   minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +0.43 [95% CI +0.34, +0.54] | rare-word err +5.97 [+5.30, +6.62]
test-clean default                  minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +2.58 [95% CI +2.43, +2.73] | rare-word err -0.37 [-0.65, -0.09]
test-clean v1_cs4_ali1.0_t0.5       minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +0.05 [95% CI +0.00, +0.10] | rare-word err +0.78 [+0.46, +1.11]
test-other greedy                   minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +0.94 [95% CI +0.82, +1.07] | rare-word err +11.18 [+10.28, +12.10]
test-other default                  minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +3.16 [95% CI +2.99, +3.33] | rare-word err -0.97 [-1.39, -0.54]
test-other v1_cs4_ali1.0_t0.5       minus vr_4gram+tr_cs3_ali0.6_t0.2: WER +0.08 [95% CI +0.02, +0.14] | rare-word err +1.30 [+0.85, +1.77]
```
