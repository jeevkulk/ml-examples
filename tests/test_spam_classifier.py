import tempfile
import unittest
from pathlib import Path

from supervised_learning.spam_classifier import (
    load_dataset,
    load_model,
    load_sklearn_model,
    predict,
    predict_sklearn,
    save_model,
    save_sklearn_model,
    stratified_split,
    train_model,
    train_sklearn_model,
)


TRAINING_DATA = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "training_emails.csv"
)


class SpamClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = load_dataset(TRAINING_DATA, "text", "label")
        cls.model = train_model(cls.examples)

    def test_training_data_contains_both_classes(self):
        labels = {example["label"] for example in self.examples}
        self.assertEqual(labels, {"ham", "spam"})

    def test_predicts_obvious_spam_and_ham(self):
        self.assertEqual(
            predict(self.model, "Claim your free cash prize now"), "spam"
        )
        self.assertEqual(
            predict(self.model, "Please review the meeting agenda tomorrow"), "ham"
        )

    def test_split_keeps_both_labels_in_training_and_test_sets(self):
        training, testing = stratified_split(self.examples, test_size=0.2, seed=7)
        self.assertEqual({row["label"] for row in training}, {"ham", "spam"})
        self.assertEqual({row["label"] for row in testing}, {"ham", "spam"})
        self.assertEqual(len(training) + len(testing), len(self.examples))

    def test_saved_model_loads_with_same_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "spam_model.json"
            save_model(self.model, model_path)
            loaded_model = load_model(model_path)

        message = "Click here to claim your free prize"
        self.assertEqual(predict(loaded_model, message), predict(self.model, message))

    def test_sklearn_model_saves_loads_and_predicts(self):
        sklearn_model = train_sklearn_model(self.examples)

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "spam_model.joblib"
            save_sklearn_model(sklearn_model, model_path)
            loaded_model = load_sklearn_model(model_path)

        message = "Claim your free cash prize now"
        self.assertEqual(
            predict_sklearn(loaded_model, message),
            predict_sklearn(sklearn_model, message),
        )


if __name__ == "__main__":
    unittest.main()
