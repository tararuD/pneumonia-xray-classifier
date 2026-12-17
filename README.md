# Pneumonia X-Ray Classifier

Look at a chest X-ray and say if the patient has pneumonia. The project compares four models, from the simplest to a small neural network that learns to read the image.

School project from my MSc at Epitech (2025). We were a team of four and each of us built our own models before comparing them. This repository has mine.

The [report](docs/REPORT.pdf) was written by the whole team. Its scores come from the final models we chose together, so they are not the same as the ones below.

> This is a student project, not a medical tool.

## Results

| Model | Correct answers | Sick patients found | Healthy patients found | Test images |
|---|---|---|---|---|
| KNN | 84.5% | 93% | 70% | 624 |
| SVM | 80.8% | 98% | 52% | 624 |
| MLP | **95.2%** | 95% | 95% | 879 |
| CNN | 92.7% | 92% | 96% | 879 |

![Right and wrong answers of each model](docs/results.png)

The first column alone is misleading. Most of the images show a sick patient, so the SVM finds almost all of them by answering "pneumonia" too often: half of the healthy patients get a wrong answer.

## How it works

```mermaid
flowchart LR
    A[Chest X-ray] --> B[HOG: direction of the edges]
    B --> C[KNN]
    B --> D[SVM]
    A --> E[Crop the black borders]
    E --> F[MLP]
    A --> G[CNN]
```

- **KNN** compares the X-ray with the 3 closest ones it knows.
- **SVM** looks for the best border between the two groups.
- **MLP** is a neural network that receives every pixel of the image.
- **CNN** is a neural network that looks for small shapes in the image first.

The dataset has almost three times more sick patients than healthy ones. KNN and SVM get extra healthy examples made with SMOTE, and for the MLP a mistake on a healthy patient costs more. During training, the images are also moved, turned or flipped a little so the models do not learn them by heart.

## Run it

You need Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the [Chest X-Ray Images](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset (5,856 images) and put it here:

```
data/chest_xray/
├── train/
├── val/
└── test/
```

Train and test a model (`knn`, `svm`, `mlp` or `cnn`):

```bash
python train.py cnn
```

Try it on one image:

```bash
python predict.py path/to/xray.jpeg --model cnn
```

## Good to know

- KNN and SVM were tested on the test folder of the dataset. The validation folder only has 16 images, so for the MLP and the CNN I mixed everything and cut it again in 70% / 15% / 15%. The scores of the two groups are not measured on the same images.
- With this new cut, two X-rays of the same patient can be in training and in the test. The scores of the MLP and the CNN are probably a little too good because of that.
- The CNN only trained for 10 rounds and the MLP for 30, so the CNN could still improve.
- The scores come from my 2025 notebooks. I cleaned up the code since then, and checked it on made-up images, not on the full dataset.

## Files

```
data.py        read the images and split them
classic.py     KNN and SVM
networks.py    MLP and CNN
train.py       train a model and test it
predict.py     try a model on one image
docs/          team report and results chart
```
