### test-clean (32 held-out speakers), list = targets + N distractors

**WER %**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 2.23 |   2.23 |   2.23 |    2.23 |
| CTC-WS default (cs=3, ali=0.6)   | 4.24 |   4.38 |   4.5  |    4.68 |
| CTC-WS tuned (cs=1, ali=1.0)     | 2.33 |   2.33 |   2.33 |    2.34 |
| + candidate retrieval only       | 2.07 |   2.08 |   2.09 |    2.12 |
| + stem/insertion guard (CTC-WS+) | 1.92 |   1.92 |   1.94 |    1.96 |
| + both                           | 1.97 |   1.97 |   1.99 |    2.01 |

**B-WER %**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 9.96 |   9.96 |   9.96 |    9.96 |
| CTC-WS default (cs=3, ali=0.6)   | 3.37 |   3.41 |   3.7  |    3.81 |
| CTC-WS tuned (cs=1, ali=1.0)     | 9.62 |   9.62 |   9.62 |    9.6  |
| + candidate retrieval only       | 5.83 |   5.83 |   5.89 |    5.96 |
| + stem/insertion guard (CTC-WS+) | 5.77 |   5.77 |   5.89 |    5.96 |
| + both                           | 6.08 |   6.08 |   6.17 |    6.23 |

**U-WER %**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 1.24 |   1.24 |   1.24 |    1.24 |
| CTC-WS default (cs=3, ali=0.6)   | 4.35 |   4.5  |   4.6  |    4.79 |
| CTC-WS tuned (cs=1, ali=1.0)     | 1.4  |   1.4  |   1.4  |    1.41 |
| + candidate retrieval only       | 1.6  |   1.6  |   1.61 |    1.64 |
| + stem/insertion guard (CTC-WS+) | 1.43 |   1.43 |   1.43 |    1.45 |
| + both                           | 1.45 |   1.45 |   1.45 |    1.47 |

**false alarms**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          |   31 |     31 |     37 |      40 |
| CTC-WS default (cs=3, ali=0.6)   | 1158 |   1214 |   1265 |    1337 |
| CTC-WS tuned (cs=1, ali=1.0)     |   52 |     53 |     59 |      66 |
| + candidate retrieval only       |  125 |    129 |    138 |     156 |
| + stem/insertion guard (CTC-WS+) |   66 |     68 |     78 |      94 |
| + both                           |   69 |     71 |     80 |      92 |

**Candidate retrieval: words per utterance and share of reference rare words kept**

| system   |     n |   cands_per_utt |   cand_recall |
|:---------|------:|----------------:|--------------:|
| hgf_only |     0 |            10.9 |         0.962 |
| ours     |     0 |            10.9 |         0.962 |
| hgf_only |  1000 |            11.9 |         0.962 |
| ours     |  1000 |            11.9 |         0.962 |
| hgf_only |  5000 |            16.4 |         0.962 |
| ours     |  5000 |            16.4 |         0.962 |
| hgf_only | 10000 |            21.7 |         0.962 |
| ours     | 10000 |            21.7 |         0.962 |

### test-other (all utterances), list = targets + N distractors

**WER %**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 4.24 |   4.24 |   4.24 |    4.24 |
| CTC-WS default (cs=3, ali=0.6)   | 6.36 |   6.46 |   6.69 |    6.92 |
| CTC-WS tuned (cs=1, ali=1.0)     | 4.25 |   4.25 |   4.25 |    4.26 |
| + candidate retrieval only       | 3.91 |   3.94 |   3.97 |    4.02 |
| + stem/insertion guard (CTC-WS+) | 3.59 |   3.62 |   3.65 |    3.66 |
| + both                           | 3.77 |   3.8  |   3.82 |    3.83 |

**B-WER %**

|                                  |     0 |   1000 |   5000 |   10000 |
|:---------------------------------|------:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 19.59 |  19.59 |  19.59 |   19.59 |
| CTC-WS default (cs=3, ali=0.6)   |  7.2  |   7.48 |   7.81 |    8.17 |
| CTC-WS tuned (cs=1, ali=1.0)     | 18.56 |  18.56 |  18.56 |   18.56 |
| + candidate retrieval only       | 13.78 |  13.93 |  13.96 |   14    |
| + stem/insertion guard (CTC-WS+) | 11.42 |  11.61 |  11.7  |   11.79 |
| + both                           | 13.63 |  13.78 |  13.83 |   13.87 |

**U-WER %**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          | 2.49 |   2.49 |   2.49 |    2.49 |
| CTC-WS default (cs=3, ali=0.6)   | 6.26 |   6.34 |   6.56 |    6.78 |
| CTC-WS tuned (cs=1, ali=1.0)     | 2.62 |   2.62 |   2.62 |    2.64 |
| + candidate retrieval only       | 2.79 |   2.8  |   2.83 |    2.88 |
| + stem/insertion guard (CTC-WS+) | 2.7  |   2.72 |   2.73 |    2.74 |
| + both                           | 2.65 |   2.66 |   2.68 |    2.69 |

**false alarms**

|                                  |    0 |   1000 |   5000 |   10000 |
|:---------------------------------|-----:|-------:|-------:|--------:|
| greedy CTC (no biasing)          |   62 |     65 |     70 |      76 |
| CTC-WS default (cs=3, ali=0.6)   | 1989 |   2039 |   2166 |    2312 |
| CTC-WS tuned (cs=1, ali=1.0)     |   99 |    103 |    111 |     127 |
| + candidate retrieval only       |  180 |    194 |    218 |     255 |
| + stem/insertion guard (CTC-WS+) |  172 |    185 |    206 |     233 |
| + both                           |  111 |    124 |    146 |     168 |

**Candidate retrieval: words per utterance and share of reference rare words kept**

| system   |     n |   cands_per_utt |   cand_recall |
|:---------|------:|----------------:|--------------:|
| hgf_only |     0 |             8.3 |         0.896 |
| ours     |     0 |             8.3 |         0.896 |
| hgf_only |  1000 |             9.2 |         0.896 |
| ours     |  1000 |             9.2 |         0.896 |
| hgf_only |  5000 |            13.3 |         0.896 |
| ours     |  5000 |            13.3 |         0.896 |
| hgf_only | 10000 |            18.2 |         0.896 |
| ours     | 10000 |            18.2 |         0.896 |
