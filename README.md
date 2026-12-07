# DSLR-Data-Science-Logistic-Regression
<p align="center">
  <img src="docs/banner.svg" alt="DSLR: Harry Potter and the Data Scientist" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white">
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557c">
  <img alt="Machine learning" src="https://img.shields.io/badge/ML-logistic%20regression-7a3fd0">
</p>

> The Sorting Hat is broken. This project rebuilds it: a classifier that predicts a student's Hogwarts house from their scores in 13 courses, written from scratch with **logistic regression**, **gradient descent** and the **one-vs-all** strategy.

## Contents

[Overview](#overview) · [Project structure](#project-structure) · [Installation](#installation) · [Usage](#usage) · [Data analysis](#data-analysis) · [The model](#the-model) · [Results](#results) · [Authors](#authors)

## Overview

Given `dataset_train.csv` (1600 students with their scores and their house), the program learns to predict the house of the 400 students of `dataset_test.csv`.

```mermaid
flowchart LR
    A[dataset_train.csv] --> B[describe + plots<br/>choose the features]
    B --> C[logreg_train.py<br/>gradient descent]
    C --> D[(weights.json)]
    E[dataset_test.csv] --> F[logreg_predict.py]
    D --> F
    F --> G[houses.csv]
```

| Step | What happens |
|---|---|
| **Analyse** | Statistics written by hand, then three plots to understand the data |
| **Train** | One yes/no logistic regression per house, trained by gradient descent |
| **Predict** | The house with the highest probability wins |

## Project structure

| File | Role |
|---|---|
| `describe.py` | Statistics of every numeric feature, computed by hand (no `describe()`, `mean()`, `std()`) |
| `histogram.py` | Score distribution per house for each course, finds the homogeneous course |
| `scatter_plot.py` | Finds and plots the two most similar features |
| `pair_plot.py` | Pair plot of the courses colored by house, to choose the training features |
| `logreg_train.py` | Trains the models and writes `weights.json` |
| `logreg_predict.py` | Reads `weights.json`, predicts the houses and writes `houses.csv` |

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv venv && source venv/bin/activate
pip install numpy pandas matplotlib seaborn
```

Put `dataset_train.csv` and `dataset_test.csv` in the project folder.

## Usage

```bash
python3 describe.py dataset_train.csv                              # statistics table
python3 histogram.py dataset_train.csv                             # homogeneous course
python3 scatter_plot.py dataset_train.csv                          # similar features
python3 pair_plot.py dataset_train.csv                             # feature choice
python3 logreg_train.py dataset_train.csv                          # creates weights.json
python3 logreg_predict.py dataset_test.csv weights.json            # creates houses.csv
```

`houses.csv` follows the required format:

```
Index,Hogwarts House
0,Hufflepuff
1,Ravenclaw
2,Gryffindor
```

`describe.py`, `logreg_train.py` and `logreg_predict.py` print a usage or error message instead of crashing when an argument or a file is missing. The three plot scripts use `dataset_train.csv` when no file is given.

## Data analysis

### `describe.py`: statistics by hand

For each numeric column it computes **count, mean, std, min, 25%, 50%, 75% and max** with plain loops. Blank cells are skipped, so counts differ between courses (Potions has 1570 values, Flying 1600). The std is the sample one (divided by `n - 1`) and the percentiles use linear interpolation, so the table matches pandas' `describe()`.

### Histogram: which course is homogeneous?

The score range of each course is cut into 20 buckets shared by all houses. Each house becomes a list of proportions, and the course score is the average, over the 6 pairs of houses, of the sum of absolute differences (0 = identical, 2 = no overlap).

<p align="center"><img src="docs/histogram.png" alt="Histogram: Care of Magical Creatures versus Charms" width="85%"></p>

**Care of Magical Creatures** (0.2256) and **Arithmancy** (0.2262) are far below the other courses (1.05 and above): the four houses overlap, so the score carries no information about the house.

### Scatter plot: which two features are similar?

<p align="center"><img src="docs/scatter.png" alt="Astronomy versus Defense Against the Dark Arts" width="45%"></p>

**Astronomy** and **Defense Against the Dark Arts** have a correlation of **-1.0**: they are the same information, so only one is needed.

### Pair plot: which features to train on?

<p align="center"><img src="docs/pairplot.png" alt="Pair plot of four courses colored by house" width="60%"></p>

Courses where the colors form separate groups separate the houses. Homogeneous courses are dropped, and so is one of every pair of duplicated courses.

## The model

For each house, the model gives a student a probability of belonging to it.

<details>
<summary><b>The maths</b></summary>

```
z        = b + w1*x1 + w2*x2 + ... + wn*xn
h        = 1 / (1 + e^(-z))                          sigmoid
cost     = -(1/m) * sum( y*log(h) + (1-y)*log(1-h) )  cross-entropy
gradient = (1/m) * X^T (h - y)
weights  = weights - learning_rate * gradient
```

</details>

| Ingredient | Choice |
|---|---|
| **Standardization** | Each course becomes `(x - mean) / std`, with the **training** mean and std saved in `weights.json`. Courses live on very different scales (Arithmancy is around 50,000, others near 0) |
| **One-vs-all** | 4 yes/no models, one per house, each with its own 1/0 labels |
| **Gradient descent** | Weights start at 0, learning rate 0.1, 1000 iterations |
| **Blank scores** | Filled with the training mean, which becomes 0 after standardization (a neutral value) |
| **Prediction** | The 4 probabilities are computed and the highest wins |

<p align="center"><img src="docs/cost.png" alt="Cost decreasing during gradient descent" width="60%"></p>

The cost of each house model decreases during training (curves reproduced with the same settings).

## Results

The subject asks for **at least 98 %** accuracy on the test set.

<p align="center"><img src="docs/confusion.png" alt="Confusion matrix on held-out students" width="45%"></p>

| Measure | Value |
|---|---|
| Held-out accuracy | **98.3 %** (1258 of 1280 students) |
| Method | 8 random splits of the training file, training on 90 % and predicting the other 10 %, which the model never saw |
| Official test score | **XX %** *(fill in after the evaluation)* |

## Authors

- *Your name* ([@your-github-username](https://github.com/your-github-username))
- *Your binome's name*

Project of the 42 school curriculum.
