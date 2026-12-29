import tempfile
import unittest
from pathlib import Path

from spam_detection import (
    classify_message,
    cross_validate,
    load_data,
    load_model,
    save_model,
    train_model,
)


class SpamDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.messages, cls.labels = load_data()
        cls.vectorizer, cls.model, cls.accuracy, _ = train_model(
            cls.messages,
            cls.labels,
        )

    def test_dataset_has_valid_labels(self) -> None:
        self.assertGreater(self.accuracy, 0.95)
        self.assertEqual(set(self.labels.unique()), {0, 1})

    def test_spam_example_is_detected(self) -> None:
        result, probability = classify_message(
            "Congratulations! You won a free prize. Claim now.",
            self.vectorizer,
            self.model,
        )
        self.assertEqual(result, "SPAM")
        self.assertGreater(probability, 0.5)

    def test_normal_example_is_not_detected_as_spam(self) -> None:
        result, probability = classify_message(
            "Hi, I will reach home at 7 pm today.",
            self.vectorizer,
            self.model,
        )
        self.assertEqual(result, "HAM")
        self.assertLess(probability, 0.5)

    def test_empty_message_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_message("   ", self.vectorizer, self.model)

    def test_saved_model_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_model(
                self.vectorizer,
                self.model,
                self.accuracy,
                path,
            )
            vectorizer, model, accuracy = load_model(path)
            result, _ = classify_message(
                "You won a cash reward. Reply now.",
                vectorizer,
                model,
            )
            self.assertEqual(result, "SPAM")
            self.assertEqual(accuracy, self.accuracy)

    def test_cross_validation_returns_valid_score(self) -> None:
        score = cross_validate(self.messages, self.labels)
        self.assertGreater(score, 0.90)


if __name__ == "__main__":
    unittest.main()
