# Machine Learning Examples

This directory contains supervised and unsupervised learning examples. The
supervised example currently includes a command-line email spam classifier.

## Spam classifier

The classifier uses a supervised Multinomial Naive Bayes model. It lowercases
email text, tokenizes it into words, and learns word frequencies from labeled
messages. At prediction time it compares the ham and spam class scores using
the learned word frequencies and Laplace smoothing.

Training evaluates the model on a stratified holdout set and prints accuracy,
spam precision, spam recall, spam F1, and confusion counts. It then trains a
final model on all provided messages and saves it as JSON.

## Requirements and installation

Python 3.9 or newer is required. The classifier uses only the Python standard
library at runtime. From this directory, install the package with:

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
[`supervised_learning/training_emails.csv`](supervised_learning/training_emails.csv).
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

Train and evaluate with the included data:

```bash
spam-classifier train --data supervised_learning/training_emails.csv
```

The default model path is `spam_model.json` in the current working directory.
Choose an explicit path if you want to keep the model elsewhere:

```bash
spam-classifier train \
  --data supervised_learning/training_emails.csv \
  --model models/spam_model.json
```

Train from a CSV with different column names:

```bash
spam-classifier train \
  --data emails.csv \
  --text-column message \
  --label-column category \
  --test-size 0.2 \
  --seed 42 \
  --alpha 1.0 \
  --model models/spam_model.json
```

Classify an email using the same model path used during training:

```bash
spam-classifier predict \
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
