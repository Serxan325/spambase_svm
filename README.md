# Spambase Email Classification with SVM

A binary email classification project using a Support Vector Machine (SVM) with an RBF kernel. The model is trained on the UCI Spambase dataset to classify emails as spam or non-spam.

## Dataset

This project uses the **Spambase** dataset from the UCI Machine Learning Repository (dataset ID: 94).

The dataset contains numerical features extracted from email messages, such as word-frequency and character-frequency measurements. The target indicates whether an email is spam.

The dataset is downloaded automatically through `ucimlrepo` when the script runs.

## Features

- Downloads the Spambase dataset using `ucimlrepo`.
- Separates input features and target labels.
- Detects numerical and categorical columns automatically.
- Handles missing numerical values with median imputation.
- Scales numerical features using `StandardScaler`.
- Handles categorical features with most-frequent imputation and one-hot encoding.
- Combines preprocessing and an SVM classifier in a Scikit-learn pipeline.
- Uses an SVM with an RBF kernel and `C=1.0`.
- Splits the data into training and test sets with stratification.
- Prints a prediction, its actual label, and the test-set score.

## Project structure

```text
spambase-svm-classification/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script fetches the dataset automatically, so an internet connection is required on the first run.

## Model workflow

1. Fetch the Spambase dataset.
2. Separate features and target labels.
3. Identify numerical and categorical columns.
4. Build preprocessing pipelines for each column type.
5. Combine preprocessing with the SVM classifier.
6. Split the data using an 80/20 train-test split and preserve class proportions with stratification.
7. Fit the model and evaluate it on the test set.

## Evaluation

The script calls `model.score(X_test, y_test)`. For Scikit-learn's `SVC` classifier, this returns **accuracy**: the proportion of test examples classified correctly.

## Notes and limitations

- The RBF kernel can model non-linear decision boundaries.
- Feature scaling is important for SVMs because the model is sensitive to feature magnitudes.
- The script uses a fixed `C=1.0` and does not perform hyperparameter tuning.
- The preprocessing pipeline includes categorical handling, although the Spambase features are numerical.
- Accuracy alone does not show how well the model handles both classes; precision, recall, F1-score, and a confusion matrix would provide a more detailed evaluation.
