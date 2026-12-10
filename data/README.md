# data/

**Nothing in this directory is committed** (see `.gitignore`). It is created on whichever
machine runs the code.

## Layout

```
data/
  MNIST/            torchvision download
  cifar-10-batches-py/    torchvision download
  cifar-100-python/       torchvision download  (contains coarse_labels — see below)
  cifar_n/
    CIFAR-10_human.pt     CIFAR-10N human annotations
    CIFAR-100_human.pt    CIFAR-100N human annotations
```

## CIFAR-N human labels

Source: [UCSC-REAL/cifar-10-100n](https://github.com/UCSC-REAL/cifar-10-100n) ·
Wei et al., ICLR 2022, arXiv [2110.12088](https://arxiv.org/abs/2110.12088).

| Set | Label key | Noise rate |
|---|---|---|
| CIFAR-10N aggregate | `aggre_label` | ~9.03 % |
| CIFAR-10N random 1 | `random_label1` | ~17.23 % |
| CIFAR-10N random 2 | `random_label2` | ~18.12 % |
| CIFAR-10N random 3 | `random_label3` | ~17.64 % |
| CIFAR-10N worst | `worse_label` | ~40.21 % |
| CIFAR-100N | `noisy_label` | ~40.20 % |

**The loader must verify these rates against the clean labels on load.** If a computed rate
does not match, the file is wrong or misaligned — fail loudly rather than training on it.

## CIFAR-100 superclasses

The raw CIFAR-100 pickle contains both `fine_labels` (100) and `coarse_labels` (20).
`torchvision` exposes **only** the fine labels, so the coarse mapping is read from the pickle
directly. It is the semantic-plausibility prior described in `plan.md` §4.4.

## If the server has no outbound internet

Download on the laptop, then push the files up:

```bash
scp -r data/cifar_n/ suchi:~/FedDiff/data/
```
