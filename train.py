"""
train.py — Train a classifier on the classic Iris dataset.

The Iris dataset is the "hello world" of machine learning. It contains 150
flowers from 3 species (setosa, versicolor, virginica). For each flower we have
4 measurements (features): sepal length, sepal width, petal length, petal width.
Our goal: learn to predict the species from those 4 measurements.

This script walks through the standard supervised-learning workflow:
    1. Load the data
    2. Split it into training and test sets
    3. Train (fit) a model on the training set
    4. Evaluate the model on the unseen test set
    5. Save the trained model to disk so we can reuse it later (see predict.py)
"""

from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Where to save the trained model. We compute the path relative to THIS file so
# the script works no matter what directory you run it from.
MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "iris_model.joblib"

# A fixed random seed. Many ML steps involve randomness (e.g. how the data is
# shuffled before splitting, how the forest picks features). Fixing the seed
# makes runs REPRODUCIBLE — you'll get the same split and the same model every
# time, which is important when learning and debugging.
RANDOM_STATE = 42


def main() -> None:
    # ------------------------------------------------------------------
    # STEP 1: Load the data.
    # ------------------------------------------------------------------
    # load_iris() returns a "Bunch" (dict-like) object.
    #   X = the features: a 150x4 array of measurements.
    #   y = the labels: 150 integers (0, 1, 2) — the species of each flower.
    # The numeric labels map to names via `iris.target_names`, e.g. 0 -> setosa.
    iris = load_iris()
    X, y = iris.data, iris.target

    print(f"Loaded {X.shape[0]} samples, each with {X.shape[1]} features.")
    print(f"Feature names: {list(iris.feature_names)}")
    print(f"Species (classes): {[str(name) for name in iris.target_names]}\n")

    # ------------------------------------------------------------------
    # STEP 2: Split into training and test sets.
    # ------------------------------------------------------------------
    # We train the model on one portion of the data and evaluate it on a
    # SEPARATE portion it has never seen. This tells us whether the model
    # actually generalizes, instead of just memorizing the training examples.
    #
    #   test_size=0.2  -> hold out 20% (30 flowers) for testing, train on 80%.
    #   random_state   -> reproducible split (see RANDOM_STATE above).
    #   stratify=y     -> keep the same proportion of each species in both sets,
    #                     so the test set is a fair, balanced sample.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)}.\n")

    # ------------------------------------------------------------------
    # STEP 3: Train (fit) the model.
    # ------------------------------------------------------------------
    # A RandomForestClassifier is an ensemble of many decision trees. Each tree
    # learns simple "if measurement > threshold" rules; the forest combines their
    # votes for a more accurate, robust prediction. It's a great beginner model:
    # strong out of the box and needs little tuning.
    #
    # `.fit()` is where the actual LEARNING happens — the model studies the
    # training features (X_train) and their correct labels (y_train).
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # STEP 4: Evaluate on the unseen test set.
    # ------------------------------------------------------------------
    # `.predict()` asks the trained model to guess the species for each test
    # flower, using only its 4 measurements (it does NOT see the true labels).
    y_pred = model.predict(X_test)

    # Accuracy = fraction of test flowers classified correctly.
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {accuracy:.3f}  ({accuracy:.1%})\n")

    # The classification report breaks performance down PER species:
    #   precision = of the flowers we labeled X, how many really were X?
    #   recall    = of the flowers that really were X, how many did we catch?
    #   f1-score  = a balance of precision and recall.
    print("Classification report (per species):")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # ------------------------------------------------------------------
    # STEP 5: Save the trained model to disk.
    # ------------------------------------------------------------------
    # joblib efficiently serializes scikit-learn models. Saving lets us reuse the
    # trained model later (in predict.py) without retraining every time.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
