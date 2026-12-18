# Paper FedSSL baselines (sources: docs/fedssl_methods_sources.md)

Protocol: K=10, 20r, α=0.1, seed=42; Acc 1%/5%/100% = linear probe.
Methods: fedsimclr, fedmoco, fedsimsiam, fedu, fedema, fedx, specloss, fedca, ldawa, fedprotocl

## UWaveGestureLibrary

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM |
|---|---:|---:|---:|---:|
| fedsimclr | 0.6562 | 0.6562 | 0.8531 | — |
| fedmoco | 0.6688 | 0.6688 | 0.8542 | — |
| fedsimsiam | 0.6542 | 0.6542 | 0.8510 | — |
| fedu | 0.6542 | 0.6542 | 0.8531 | — |
| fedema | 0.6542 | 0.6542 | 0.8531 | — |
| fedx | 0.6667 | 0.6667 | 0.8552 | — |
| specloss | 0.6531 | 0.6531 | 0.8531 | — |
| fedca | 0.6542 | 0.6542 | 0.8510 | — |
| ldawa | 0.6542 | 0.6542 | 0.8542 | — |
| fedprotocl | 0.6604 | 0.6604 | 0.8500 | — |

## SelfRegulationSCP1

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM |
|---|---:|---:|---:|---:|
| fedsimclr | 0.5882 | 0.7827 | 0.8203 | — |
| fedmoco | 0.5859 | 0.7827 | 0.8225 | — |
| fedsimsiam | 0.6177 | 0.7816 | 0.7907 | — |
| fedu | 0.5472 | 0.7611 | 0.8089 | — |
| fedema | 0.5791 | 0.7861 | 0.8043 | — |
| fedx | 0.5893 | 0.7577 | 0.8248 | — |
| specloss | 0.6359 | 0.7816 | 0.8180 | — |
| fedca | 0.6121 | 0.7838 | 0.7941 | — |
| ldawa | 0.6007 | 0.7907 | 0.8237 | — |
| fedprotocl | 0.5165 | 0.7588 | 0.8259 | — |

## Epilepsy

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM |
|---|---:|---:|---:|---:|
| fedsimclr | 0.5121 | 0.5942 | 0.7754 | — |
| fedmoco | 0.5193 | 0.5966 | 0.7826 | — |
| fedsimsiam | 0.5121 | 0.5749 | 0.7705 | — |
| fedu | 0.5097 | 0.5773 | 0.7705 | — |
| fedema | 0.5097 | 0.5773 | 0.7705 | — |
| fedx | 0.5145 | 0.5821 | 0.7729 | — |
| specloss | 0.5193 | 0.5797 | 0.7754 | — |
| fedca | 0.5193 | 0.5821 | 0.7899 | — |
| ldawa | 0.5072 | 0.5749 | 0.7705 | — |
| fedprotocl | 0.5097 | 0.5773 | 0.7729 | — |

## LSST

| Method | FT 1% | FT 5% | Acc100% (LP) | SVM |
|---|---:|---:|---:|---:|
| fedsimclr | 0.2069 | 0.2910 | 0.5415 | — |
| fedmoco | 0.2106 | 0.2881 | 0.5473 | — |
| fedsimsiam | 0.2033 | 0.2745 | 0.5287 | — |
| fedu | 0.2040 | 0.2695 | 0.5334 | — |
| fedema | 0.2041 | 0.2687 | 0.5331 | — |
| fedx | 0.2107 | 0.2798 | 0.5460 | — |
| specloss | 0.2067 | 0.2744 | 0.5438 | — |
| fedca | 0.2129 | 0.3016 | 0.5461 | — |
| ldawa | 0.2041 | 0.2694 | 0.5345 | — |
| fedprotocl | 0.2049 | 0.2730 | 0.5366 | — |
