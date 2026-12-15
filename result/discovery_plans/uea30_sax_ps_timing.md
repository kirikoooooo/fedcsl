# UEA SAX → p(s) timing（原方案）

- protocol: K=10, alpha=0.1, seed=42, windows-per-scale=600, method=sax
- path: extract_windows_labels → method_sax → build_distributions
- datasets_done=27 ok=26

| dataset | n_train | C | T | windows_s | sax_s | dist_s | total_to_ps_s | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ERing | 30 | 4 | 65 | 0.032 | 2.362 | 0.0013 | 2.395 | True |
| Libras | 180 | 2 | 45 | 0.078 | 3.025 | 0.0013 | 3.104 | True |
| AtrialFibrillation | 15 | 2 | 640 | 0.15 | 5.135 | 0.0015 | 5.286 | True |
| BasicMotions | 40 | 6 | 100 | 0.076 | 4.27 | 0.0009 | 4.346 | True |
| RacketSports | 151 | 6 | 30 | 0.181 | 2.499 | 0.0012 | 2.681 | True |
| Epilepsy | 137 | 3 | 206 | 0.284 | 5.417 | 0.003 | 5.704 | True |
| JapaneseVowels | 270 | 12 | 26 | 0.767 | 2.785 | 0.0013 | 3.553 | True |
| Handwriting | 150 | 3 | 152 | 0.211 | 5.058 | 0.0014 | 5.271 | True |
| PenDigits | 7494 | 2 | 8 | 2.768 | 0.88 | 0.0008 | 3.649 | True |
| StandWalkJump | 12 | 4 | 2500 | 5.197 | 5.467 | 0.0017 | 10.665 | True |
| UWaveGestureLibrary | 120 | 3 | 315 | 0.471 | 5.184 | 0.0017 | 5.657 | True |
| NATOPS | 180 | 24 | 51 | 0.957 | 3.909 | 0.0016 | 4.867 | True |
| FingerMovements | 316 | 28 | 50 | 1.971 | 3.934 | 0.0011 | 5.906 | True |
| ArticularyWordRecognition | 275 | 9 | 144 | 1.174 | 5.024 | 0.0014 | 6.199 | True |
| LSST | 2459 | 6 | 36 | 3.044 | 3.208 | 0.0014 | 6.254 | True |
| CharacterTrajectories | 1422 | 3 | 180 | 3.231 | 5.166 | 0.0015 | 8.399 | True |
| Cricket | 108 | 6 | 1197 | 16.848 | 5.362 | 0.0018 | 22.211 | True |
| HandMovementDirection | 160 | 10 | 400 | 3.509 | 5.356 | 0.001 | 8.865 | True |
| SelfRegulationSCP1 | 268 | 6 | 896 | 29.787 | 5.465 | 0.0014 | 35.254 | True |
| SelfRegulationSCP2 | 200 | 7 | 1152 | 34.039 | 5.464 | 0.0014 | 39.504 | True |
| EthanolConcentration | 261 | 3 | 1751 | 42.919 | 5.434 | 0.0016 | 48.355 | True |
| SpokenArabicDigits | 6599 | 13 | 93 | 32.673 | 4.726 | 0.0015 | 37.4 | True |
| Heartbeat | 204 | 61 | 405 | 30.938 | 5.374 | 0.001 | 36.313 | True |
| PhonemeSpectra | 3315 | 11 | 217 | 42.224 | 5.183 | 0.0009 | 47.409 | True |
| EigenWorms |  |  |  |  |  |  | 231.59 | False |
| DuckDuckGeese | 50 | 1345 | 270 | 129.715 | 5.306 | 0.001 | 135.022 | True |
| PEMS-SF | 267 | 963 | 144 | 1046.662 | 5.087 | 0.0015 | 1051.751 | True |

Sum total_to_ps_s (ok only) = **1546.02 s** (25.77 min).
