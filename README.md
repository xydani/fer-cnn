# Facial Emotion Recognition: A Comparative Study between a Custom CNN and Fine-Tuned Xception

## Project Overview
This repository contains the code and resources for a comparative study on Facial Emotion Recognition (FER). The goal is to classify human faces into 7 standard emotional categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral). 

The project evaluates two distinct deep learning approaches:
1. **Custom CNN**: A Convolutional Neural Network built and trained from scratch.
2. **Fine-Tuned Xception**: A pre-trained state-of-the-art architecture adapted via Transfer Learning.

A key focus of this research is assessing **Cross-Dataset Generalization**. The models are trained primarily on the [FER-2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013/data) and subsequently tested on the [FANE Dataset](https://www.kaggle.com/datasets/furcifer/fane-facial-expressions-and-emotion-dataset) to analyze performance drops due to domain shift.

---

## Project Structure

```text
fer-cnn/
├── data/
│   └── raw/                        # Original datasets (FER-2013, FANE)
├── docs/                           # Report
├── models_saved/                   # Saved weights (.keras) of the trained runs
├── notebooks/
│   └── run_experiments.ipynb       # Colab notebook, runs every experiment on GPU
├── results/
│   ├── figures/                    # EDA plots, confusion matrices, curves
│   └── metrics/                    # Per-class reports and CSV tables
├── src/
│   ├── models/
│   │   ├── custom_cnn.py           # Custom CNN architecture definition
│   │   └── xception_finetune.py    # Transfer learning architecture definition
│   ├── data_loader.py              # Dataset loading and augmentation pipelines
│   ├── eda.py                      # Exploratory Data Analysis script
│   ├── train.py                    # Training script
│   ├── evaluate.py                 # Evaluation on both test sets
│   ├── compare_runs.py             # Cross-run tables and comparison figures
│   ├── plot_results.py             # Training curves and generalization gap
│   └── utils.py                    # Helper functions (seeds, parameter counts)
├── config.py                       # Global parameters and path definitions
├── requirements.txt
└── README.md
```

## Installation & Setup

> **NOTE:** This project has been done using **Python 3.11**.


**1. Clone the repository**
```bash
git clone https://github.com/xydani/fer-cnn.git
cd fer-cnn
```

**2. Create a virtual environment (Recommended)**

On Linux/macOS:
```bash
python -m venv venv
source venv/bin/activate
```

On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

Install the required packages using the generated requirements.txt file:
```bash
pip install -r requirements.txt
```

**4. Data Preparation**

Ensure your folder structure matches the paths defined in the root config.py file. Place the downloaded FER-2013 and FANE datasets inside the data/raw/ directory:

```text
fer-cnn/
├── config.py                 <-- Global parameters and paths
└── data/
    └── raw/                  <-- Extract FER-2013 and FANE here
        ├── fer-2013/{train,test}/<class>/
        └── fane_data/<class>/
```

---

## Experiments

Eight configurations are trained, all on FER-2013 and all evaluated on both
FER-2013 test and FANE.

| Run | Model | Batch | Warm-up | Retrained part |
|---|---|---|---|---|
| `custom_cnn_bs32` | Custom CNN | 32 | — | whole network, from scratch |
| `custom_cnn_bs64` | Custom CNN | 64 | — | whole network, from scratch |
| `xception_1phase_bs32` | Xception | 32 | no | from `block14` on (24.6%) |
| `xception_2phase_bs32` | Xception | 32 | 5 epochs | from `block14` on (24.6%) |
| `xception_half_bs32` | Xception | 32 | 5 epochs | from `block8` on (71.8%), half of the convolutional layers |
| `xception_full_bs32` | Xception | 32 | 5 epochs | whole base (99.5%) |
| `custom_cnn_weighted_bs64` | Custom CNN | 64 | — | as `custom_cnn_bs64`, class-weighted loss |
| `xception_full_weighted_bs32` | Xception | 32 | 5 epochs | as `xception_full_bs32`, class-weighted loss |

Each comparison isolates one variable, so it has a single possible cause. The
five configurations in the results table below were repeated with seeds 43 and 44
on the same train/validation split.

## Usage

Run the scripts from the repository root.

```bash
python src/eda.py                                    # dataset figures and counts
python src/train.py --model custom_cnn --run_name custom_cnn_bs64 \
                    --epochs 100 --batch_size 64
python src/evaluate.py --runs custom_cnn_bs64        # both test sets
python src/compare_runs.py                           # cross-run tables and figures
python src/plot_results.py --runs custom_cnn xception
```

Every artifact of a run is keyed by its `--run_name`, so configurations that
differ only in batch size or fine-tuning depth never overwrite each other.
`--fine_tune_from` sets the unfreezing depth of Xception, `--class_weight`
weights the training loss by inverse class frequency and `--seed` repeats a run.

Training on CPU is slow. `notebooks/run_experiments.ipynb` runs the eight
configurations on a Colab GPU. It clones this repository, downloads both datasets
from Kaggle and archives the output to Google Drive in a copy of this folder
structure. The first five runs were trained that way, the other three and the
repeated seeds on Kaggle with the same scripts and the same GPU model.

## Results

Mean and standard deviation over three seeds. The other three configurations
were trained once and are in `results/metrics/all_runs.csv`.

| Model | Accuracy FER-2013 | Macro-F1 | Accuracy FANE | Macro-F1 |
|---|---|---|---|---|
| Custom CNN | 61.13 ± 1.04% | 0.528 ± 0.026 | 36.69 ± 1.91% | 0.318 ± 0.024 |
| Custom CNN, class weights | 57.19 ± 1.54% | 0.505 ± 0.031 | 33.29 ± 1.75% | 0.286 ± 0.026 |
| Xception, half unfrozen | 61.74 ± 0.81% | 0.574 ± 0.021 | 32.46 ± 1.76% | 0.274 ± 0.025 |
| Xception, full fine-tuning | 66.05 ± 0.17% | 0.620 ± 0.016 | 37.87 ± 0.35% | 0.343 ± 0.010 |
| Xception, full fine-tuning, class weights | 65.29 ± 0.51% | 0.641 ± 0.006 | 39.08 ± 1.23% | 0.360 ± 0.011 |

Full fine-tuning beats the custom CNN by 4.92 accuracy points on FER-2013
(95% CI ±2.49), while its lead on FANE is not statistically significant
(1.18 ± 4.55). Every configuration loses more than 20 accuracy points crossing
to FANE, and pretraining on ImageNet does not measurably reduce that loss.

Full details in the report under `docs/`.
