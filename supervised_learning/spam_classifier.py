"""Train and use a supervised Naive Bayes email spam classifier.

CSV files must contain a message-text column and a label column. Labels may be
"spam"/"ham" (or 1/0, respectively); the defaults are "text" and "label".
"""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, TypedDict, cast


class EmailExample(TypedDict):
    text: str
    label: str


class Model(TypedDict):
    version: int
    classes: List[str]
    document_counts: Dict[str, int]
    token_counts: Dict[str, Dict[str, int]]
    vocabulary_size: int
    alpha: float


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
CLASSES = ("ham", "spam")
LABELS = {
    "ham": "ham",
    "not spam": "ham",
    "non-spam": "ham",
    "0": "ham",
    "spam": "spam",
    "junk": "spam",
    "1": "spam",
}


def tokenize(text: str) -> List[str]:
    """Convert message text into lowercase word tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def normalize_label(label: str, row_number: int) -> str:
    normalized = LABELS.get(label.strip().lower())
    if normalized is None:
        raise ValueError(
            "CSV row {} has unsupported label {!r}; use ham/spam or 0/1.".format(
                row_number, label
            )
        )
    return normalized


def load_dataset(
    csv_path: Path, text_column: str, label_column: str
) -> List[EmailExample]:
    examples: List[EmailExample] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("The CSV file must include a header row.")
        missing_columns = [
            column
            for column in (text_column, label_column)
            if column not in reader.fieldnames
        ]
        if missing_columns:
            raise ValueError(
                "CSV is missing required column(s): {}.".format(
                    ", ".join(missing_columns)
                )
            )

        for row_number, row in enumerate(reader, start=2):
            text = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip()
            if not text and not label:
                continue
            if not text:
                raise ValueError(
                    "CSV row {} has a label but no message text.".format(row_number)
                )
            if not label:
                raise ValueError(
                    "CSV row {} has message text but no label.".format(row_number)
                )
            examples.append(
                {
                    "text": text,
                    "label": normalize_label(label, row_number),
                }
            )

    if not examples:
        raise ValueError("The CSV file contains no labeled email messages.")
    if {example["label"] for example in examples} != set(CLASSES):
        raise ValueError("Training data must contain both ham and spam examples.")
    return examples


def stratified_split(
    examples: List[EmailExample], test_size: float, seed: int
) -> tuple[List[EmailExample], List[EmailExample]]:
    grouped = {label: [] for label in CLASSES}
    for example in examples:
        grouped[example["label"]].append(example)

    random_generator = random.Random(seed)
    training: List[EmailExample] = []
    testing: List[EmailExample] = []
    for label in CLASSES:
        group = grouped[label]
        if len(group) < 2:
            raise ValueError(
                "Need at least two {} examples for a train/test split.".format(label)
            )
        random_generator.shuffle(group)
        test_count = max(1, round(len(group) * test_size))
        test_count = min(test_count, len(group) - 1)
        testing.extend(group[:test_count])
        training.extend(group[test_count:])

    random_generator.shuffle(training)
    random_generator.shuffle(testing)
    return training, testing


def train_model(examples: List[EmailExample], alpha: float = 1.0) -> Model:
    document_counts = {label: 0 for label in CLASSES}
    token_counts: Dict[str, Counter[str]] = {
        label: Counter() for label in CLASSES
    }

    for example in examples:
        label = example["label"]
        document_counts[label] += 1
        token_counts[label].update(tokenize(example["text"]))

    vocabulary = set()
    for counts in token_counts.values():
        vocabulary.update(counts)
    if not vocabulary:
        raise ValueError("Training messages contain no word tokens.")

    return {
        "version": 1,
        "classes": list(CLASSES),
        "document_counts": document_counts,
        "token_counts": {
            label: dict(token_counts[label]) for label in CLASSES
        },
        "vocabulary_size": len(vocabulary),
        "alpha": alpha,
    }


def predict(model: Model, text: str) -> str:
    tokens = Counter(tokenize(text))
    total_documents = sum(model["document_counts"].values())
    vocabulary_size = model["vocabulary_size"]
    scores: Dict[str, float] = {}

    for label in model["classes"]:
        class_documents = model["document_counts"][label]
        class_tokens = model["token_counts"][label]
        total_class_tokens = sum(class_tokens.values())
        score = math.log(class_documents / total_documents)
        denominator = total_class_tokens + model["alpha"] * vocabulary_size
        for token, count in tokens.items():
            token_count = class_tokens.get(token, 0)
            score += count * math.log(
                (token_count + model["alpha"]) / denominator
            )
        scores[label] = score

    return max(scores, key=scores.get)


def print_metrics(actual: List[str], predicted: List[str]) -> None:
    true_spam = sum(
        actual_label == "spam" and predicted_label == "spam"
        for actual_label, predicted_label in zip(actual, predicted)
    )
    false_spam = sum(
        actual_label == "ham" and predicted_label == "spam"
        for actual_label, predicted_label in zip(actual, predicted)
    )
    missed_spam = sum(
        actual_label == "spam" and predicted_label == "ham"
        for actual_label, predicted_label in zip(actual, predicted)
    )
    correct = sum(
        actual_label == predicted_label
        for actual_label, predicted_label in zip(actual, predicted)
    )

    precision = true_spam / (true_spam + false_spam) if true_spam + false_spam else 0
    recall = true_spam / (true_spam + missed_spam) if true_spam + missed_spam else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    print("Held-out evaluation:")
    print("  Accuracy:         {:.3f}".format(correct / len(actual)))
    print("  Spam precision:   {:.3f}".format(precision))
    print("  Spam recall:      {:.3f}".format(recall))
    print("  Spam F1:          {:.3f}".format(f1))
    print("  Confusion counts (actual rows; predicted ham, spam):")
    for label in CLASSES:
        counts = [
            sum(
                actual_label == label and predicted_label == predicted_label_value
                for actual_label, predicted_label in zip(actual, predicted)
            )
            for predicted_label_value in CLASSES
        ]
        print("    {}: {}, {}".format(label, counts[0], counts[1]))


def save_model(model: Model, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("w", encoding="utf-8") as model_file:
        json.dump(model, model_file, ensure_ascii=False, indent=2)
        model_file.write("\n")


def load_model(model_path: Path) -> Model:
    with model_path.open("r", encoding="utf-8") as model_file:
        raw_model = json.load(model_file)
    if not isinstance(raw_model, dict) or raw_model.get("version") != 1:
        raise ValueError("Unsupported or invalid model file.")

    required_keys = {
        "classes",
        "document_counts",
        "token_counts",
        "vocabulary_size",
        "alpha",
    }
    if not required_keys.issubset(raw_model):
        raise ValueError("Model file is missing required fields.")
    model = cast(Model, raw_model)
    if (
        model["classes"] != list(CLASSES)
        or model["vocabulary_size"] <= 0
        or model["alpha"] <= 0
        or any(model["document_counts"].get(label, 0) <= 0 for label in CLASSES)
        or any(label not in model["token_counts"] for label in CLASSES)
    ):
        raise ValueError("Model file contains invalid classifier data.")
    return model


def train_sklearn_model(examples: List[EmailExample], alpha: float = 1.0):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline

    model = Pipeline(
        [
            ("vectorizer", CountVectorizer(lowercase=True)),
            ("classifier", MultinomialNB(alpha=alpha)),
        ]
    )
    model.fit(
        [example["text"] for example in examples],
        [example["label"] for example in examples],
    )
    return model


def predict_sklearn(model, text: str) -> str:
    return str(model.predict([text])[0])


def save_sklearn_model(model, model_path: Path) -> None:
    import joblib

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)


def load_sklearn_model(model_path: Path):
    import joblib

    return joblib.load(model_path)


def print_sklearn_metrics(actual: List[str], predicted: List[str]) -> None:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    print("Held-out evaluation:")
    print("  Accuracy:         {:.3f}".format(accuracy_score(actual, predicted)))
    print(
        "  Spam precision:   {:.3f}".format(
            precision_score(actual, predicted, pos_label="spam", zero_division=0)
        )
    )
    print(
        "  Spam recall:      {:.3f}".format(
            recall_score(actual, predicted, pos_label="spam", zero_division=0)
        )
    )
    print(
        "  Spam F1:          {:.3f}".format(
            f1_score(actual, predicted, pos_label="spam", zero_division=0)
        )
    )
    print("  Confusion counts (actual rows; predicted ham, spam):")
    matrix = confusion_matrix(actual, predicted, labels=list(CLASSES))
    for label, counts in zip(CLASSES, matrix):
        print("    {}: {}, {}".format(label, int(counts[0]), int(counts[1])))


def run_sklearn_train(args: argparse.Namespace) -> None:
    from sklearn.model_selection import train_test_split

    examples = load_dataset(Path(args.data), args.text_column, args.label_column)
    texts = [example["text"] for example in examples]
    labels = [example["label"] for example in examples]

    training_texts, testing_texts, training_labels, testing_labels = (
        train_test_split(
            texts,
            labels,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=labels,
        )
    )
    training_examples = [
        {"text": text, "label": label}
        for text, label in zip(training_texts, training_labels)
    ]
    evaluation_model = train_sklearn_model(training_examples, args.alpha)
    predicted = [
        predict_sklearn(evaluation_model, text) for text in testing_texts
    ]
    print_sklearn_metrics(testing_labels, predicted)

    final_model = train_sklearn_model(examples, args.alpha)
    model_path = Path(args.model or "models/spam_model.joblib")
    save_sklearn_model(final_model, model_path)
    print(
        "Saved model trained on {} messages to {}.".format(
            len(examples), model_path
        )
    )


def run_train(args: argparse.Namespace) -> None:
    if args.implementation == "sklearn":
        run_sklearn_train(args)
        return

    run_custom_train(args)


def run_custom_train(args: argparse.Namespace) -> None:
    examples = load_dataset(Path(args.data), args.text_column, args.label_column)
    training, testing = stratified_split(examples, args.test_size, args.seed)
    evaluation_model = train_model(training, args.alpha)
    actual = [example["label"] for example in testing]
    predicted = [
        predict(evaluation_model, example["text"]) for example in testing
    ]
    print_metrics(actual, predicted)

    final_model = train_model(examples, args.alpha)
    model_path = Path(args.model or "models/spam_model.json")
    save_model(final_model, model_path)
    print(
        "Saved model trained on {} messages to {}.".format(
            len(examples), model_path
        )
    )


def run_predict(args: argparse.Namespace) -> None:
    model_path = Path(
        args.model
        or (
            "models/spam_model.joblib"
            if args.implementation == "sklearn"
            else "models/spam_model.json"
        )
    )
    if args.implementation == "sklearn":
        model = load_sklearn_model(model_path)
        label = predict_sklearn(model, args.text)
    else:
        model = load_model(model_path)
        label = predict(model, args.text)
    print("Spam" if label == "spam" else "Not spam")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and use a supervised email spam classifier."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train from a labeled CSV")
    train_parser.add_argument("--data", required=True, help="path to labeled CSV")
    train_parser.add_argument(
        "--model",
        default=None,
        help="output model path (default: models/spam_model.joblib or models/spam_model.json)",
    )
    train_parser.add_argument(
        "--implementation",
        choices=("sklearn", "custom"),
        default="sklearn",
        help="classifier implementation (default: sklearn)",
    )
    train_parser.add_argument(
        "--text-column", default="text", help="CSV column containing email text"
    )
    train_parser.add_argument(
        "--label-column", default="label", help="CSV column containing ham/spam labels"
    )
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="fraction held out for evaluation (default: 0.2)",
    )
    train_parser.add_argument(
        "--seed", type=int, default=42, help="random seed for reproducible evaluation"
    )
    train_parser.add_argument(
        "--alpha", type=float, default=1.0, help="Laplace smoothing value"
    )
    train_parser.set_defaults(handler=run_train)

    predict_parser = subparsers.add_parser(
        "predict", help="classify one email using a saved model"
    )
    predict_parser.add_argument(
        "--model",
        default=None,
        help="saved model path (default: models/spam_model.joblib or models/spam_model.json)",
    )
    predict_parser.add_argument(
        "--implementation",
        choices=("sklearn", "custom"),
        default="sklearn",
        help="classifier implementation (default: sklearn)",
    )
    predict_parser.add_argument("--text", required=True, help="email text to classify")
    predict_parser.set_defaults(handler=run_predict)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        if not 0 < args.test_size < 1:
            parser.error("--test-size must be between 0 and 1.")
        if args.alpha <= 0:
            parser.error("--alpha must be greater than 0.")
    elif not Path(
        args.model
        or (
            "models/spam_model.joblib"
            if args.implementation == "sklearn"
            else "models/spam_model.json"
        )
    ).is_file():
        model_path = args.model or (
            "models/spam_model.joblib"
            if args.implementation == "sklearn"
            else "models/spam_model.json"
        )
        parser.error(
            "model file {!r} not found; train one first with '{} train "
            "--data <labeled-emails.csv> --model {}'.".format(
                model_path, parser.prog, model_path
            )
        )
    args.handler(args)


if __name__ == "__main__":
    main()
