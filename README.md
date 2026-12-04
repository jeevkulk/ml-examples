# Machine Learning Examples

This directory contains supervised and unsupervised learning examples. The
supervised example currently includes a command-line email spam classifier.

## Spam classifier

Scikit-learn is the default implementation. It uses a
`CountVectorizer` and `MultinomialNB` pipeline to learn word frequencies from
labeled messages.

The original standard-library implementation remains available for comparison
through `--implementation custom`. It lowercases email text, tokenizes it into
words, and compares ham and spam class scores using Laplace smoothing.

Training evaluates the model on a stratified holdout set and prints accuracy,
spam precision, spam recall, spam F1, and confusion counts. It then trains a
final model on all provided messages and saves it.

## Workflow

```mermaid
flowchart LR
    CSV[Labeled email CSV] --> Load[Load and validate data]
    Load --> Split[Stratified train/test split]
    Split --> EvalTrain[Train evaluation model]
    EvalTrain --> Evaluate[Predict test messages]
    Evaluate --> Metrics[Print accuracy and spam metrics]
    Split --> FinalTrain[Train final model on all messages]
    FinalTrain --> Model[(models/spam_model.joblib)]
    Model --> LoadModel[Load saved model]
    Email[Email text] --> Vectorize[Vectorize text]
    Vectorize --> Predict[Scikit-learn Naive Bayes]
    Predict --> LoadModel
    LoadModel --> Result[Spam or Not spam]
```

## Requirements and installation

Python 3.9 or newer is required. The scikit-learn implementation requires
scikit-learn, which is installed automatically with the package:

```bash
python -m pip install .
```

This installs the `spam-classifier` command. You can also run the script
directly without installing:

```bash
python supervised_learning/spam_classifier.py --help
```

## Training data

The example dataset is
[`data/training_emails.csv`](data/training_emails.csv).
It has `text` and `label` columns, with `ham` or `spam` labels. The examples are
synthetic and intended to demonstrate the workflow; use a larger, representative
labeled dataset for meaningful real-world results.

A custom CSV must have a header row and one message and label per row. By
default, the classifier expects columns named `text` and `label`. Labels may be
`ham`, `not spam`, `non-spam`, or `0` for ham, and `spam`, `junk`, or `1` for
spam. Both classes must be present, with at least two messages in each class
for the default train/test evaluation.

Example:

```csv
text,label
"Please review the meeting notes",ham
"Claim your free prize now",spam
```

## Commands

Run these commands from this directory after installation.

Train and evaluate with the scikit-learn implementation and included data:

```bash
spam-classifier train --data data/training_emails.csv
```

The default scikit-learn model path is `models/spam_model.joblib`.
Choose another filename under `models/` if you want to keep multiple models:

```bash
spam-classifier train \
  --data data/training_emails.csv \
  --model models/spam_model.joblib
```

Train with the original standard-library implementation:

```bash
spam-classifier train \
  --data data/training_emails.csv \
  --implementation custom \
  --model models/spam_model.json
```

The custom implementation uses `models/spam_model.json` by default.

Classify an email using the same model path used during training:

```bash
spam-classifier predict \
  --model models/spam_model.joblib \
  --text "Claim your free prize now"
```

Use `--implementation custom` with a JSON model to compare the original
implementation:

```bash
spam-classifier predict \
  --implementation custom \
  --model models/spam_model.json \
  --text "Claim your free prize now"
```

The result is printed as `Spam` or `Not spam`. If no model file exists, run the
training command first. Model paths are relative to the current working
directory unless you provide an absolute path.

## Tests

Run the unit tests from this directory:

```bash
python -m unittest discover -s tests -v
```
