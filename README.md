# Reproducing PyTorch’s CIFAR-10 classifier

This project reproduces PyTorch’s *Training a Classifier* tutorial and checks how the same trained model performs on a separately collected test set. An Osaka University technical report recorded **56% test accuracy** in its own two-epoch run of the recipe, with the result printed to whole-percent precision. [Archived tutorial](https://github.com/pytorch/tutorials/blob/afcd669d56554c2ef46f2da92edbfaf8c54043ec/beginner_source/blitz/cifar10_tutorial.py) · [Technical report, §3.2](https://www.jwri.osaka-u.ac.jp/~tecd/technicalreport20230206.pdf#page=19)

## Results

| Training seed | CIFAR-10 test accuracy | CIFAR-10.1 v6 test accuracy | Change (percentage points) |
| ---: | ---: | ---: | ---: |
| 7 | 51.43% | 38.70% | −12.73 |
| 21 | 53.35% | 41.40% | −11.95 |
| 42 | 54.82% | 43.75% | −11.07 |
| **Mean** | **53.20%** | **41.28%** | **−11.92** |
| Standard deviation (percentage points) | 1.70 | 2.53 | 0.83 |

The original test-set mean was **2.80 percentage points below** the report’s displayed 56%. Mean macro-F1, the average F1 score across the ten classes, went from 0.529 to 0.406 on the fresh test set. [Metrics by seed](results/metrics.json)

![Accuracy for the same three checkpoints on both test sets. The mean falls from 53.20% to 41.28%.](results/accuracy.png)

The largest class-level declines were automobile and airplane, at **28.13** and **21.10** percentage points. CIFAR-10.1 v6 has 200 images per class, so these class-level differences describe the images in the two test sets.

![Mean accuracy change across all ten classes, with the largest declines for automobile and airplane.](results/class-gaps.png)

## How the experiment ran

- **Software.** PyTorch 2.5.1, TorchVision 0.20.1, NumPy 1.26.4, and Matplotlib 3.9.3. The runs used Python 3.10.4 on a local CPU. The reference report used Colab with CUDA. [Pinned dependencies](requirements.txt)
- **Training.** The tutorial’s 62,006-parameter CNN has two 5×5 convolutional layers and three fully connected layers. Each seed trained on the same 50,000 CIFAR-10 images for two epochs in batches of four, with cross-entropy loss, SGD, a learning rate of 0.001, and momentum of 0.9. RGB values were scaled to the range from −1 to 1. Seeds 7, 21, and 42 controlled initialization and shuffling. [Training code](train.py)
- **Evaluation.** Each final checkpoint was saved and reloaded, then scored on the 10,000 original CIFAR-10 test images and 2,000 separately collected CIFAR-10.1 v6 images. Both evaluations used identical weights and image normalization. [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) · [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1#loading-the-dataset)

## Run it again

With Python 3.10, run these commands from the project root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python plot_results.py runs/reproduction/metrics.json
```

The training script verifies the dataset cache and saves a checkpoint, loss history, and confusion matrices for each run.

## Run provenance

The tutorial commit identifies the baseline recipe. The pinned package versions specify the software used to train and evaluate the model. [Archived source details](references/tutorial-source.json) · [Pinned dependencies](requirements.txt)
