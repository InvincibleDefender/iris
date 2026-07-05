"""
predict.py — Use the trained Iris model to classify a new flower.

Run train.py first so the model file exists. Then either:

  1. Run with no arguments to use the built-in example measurements:
         python predict.py

  2. Pass four measurements (in centimeters), in this order:
         sepal_length  sepal_width  petal_length  petal_width
     e.g.:
         python predict.py 6.0 2.7 5.1 1.6
"""

import sys
from pathlib import Path

import joblib
from sklearn.datasets import load_iris

# Same model location train.py wrote to (computed relative to this file).
MODEL_PATH = Path(__file__).parent / "models" / "iris_model.joblib"

# A sensible default so `python predict.py` just works with no arguments.
# These four numbers are one flower's measurements, in centimeters.
EXAMPLE_MEASUREMENTS = [6.0, 2.7, 5.1, 1.6]


def parse_measurements(argv: list[str]) -> list[float]:
    """Read the 4 measurements from the command line, or fall back to the example."""
    # argv[0] is the script name, so the actual arguments start at argv[1].
    args = argv[1:]

    if not args:
        print("No measurements given — using the built-in example.\n")
        return EXAMPLE_MEASUREMENTS

    if len(args) != 4:
        sys.exit(
            f"Expected exactly 4 measurements "
            f"(sepal_length sepal_width petal_length petal_width), got {len(args)}."
        )

    try:
        return [float(value) for value in args]
    except ValueError:
        sys.exit("All four measurements must be numbers, e.g. 6.0 2.7 5.1 1.6")


def main() -> None:
    # Guard against the common beginner mistake of predicting before training.
    if not MODEL_PATH.exists():
        sys.exit(
            f"Model not found at {MODEL_PATH}.\n"
            "Train it first by running:  python train.py"
        )

    # Load the model we trained and saved in train.py. No retraining needed.
    model = joblib.load(MODEL_PATH)

    # We also load the dataset's metadata purely to map the model's numeric
    # prediction (0, 1, 2) back to a human-readable species name.
    target_names = load_iris().target_names

    measurements = parse_measurements(sys.argv)

    # scikit-learn expects a 2D input: a LIST of samples, where each sample is a
    # list of features. We have one flower, so we wrap it in another list.
    samples = [measurements]

    # predict() returns an array of numeric labels (one per input sample).
    predicted_label = model.predict(samples)[0]
    species_name = target_names[predicted_label]

    # predict_proba() gives the model's confidence for each species, which is a
    # nice way to see HOW sure it is, not just its final answer.
    probabilities = model.predict_proba(samples)[0]

    print(f"Measurements (cm): {measurements}")
    print(f"Predicted species: {species_name}\n")

    print("Confidence per species:")
    for name, probability in zip(target_names, probabilities):
        print(f"  {name:<12} {probability:.1%}")


if __name__ == "__main__":
    main()
