# Iris Classifier 🌸

A beginner machine-learning project: train a **RandomForest** classifier to
predict the species of an Iris flower from four measurements (sepal length,
sepal width, petal length, petal width).

This is the classic "hello world" of ML. It demonstrates the standard
supervised-learning workflow end to end: **load → split → train → evaluate →
save → predict.**

## What's here

| File               | Purpose                                                        |
| ------------------ | ------------------------------------------------------------- |
| `train.py`         | Loads the data, trains the model, prints accuracy, saves it.   |
| `predict.py`       | Loads the saved model and predicts the species of a new flower.|
| `requirements.txt` | Pinned dependency versions for reproducible results.           |
| `Dockerfile`       | Runs the project in a container (no local Python setup needed).|
| `.dockerignore`    | Keeps the Docker image small.                                  |
| `models/`          | Where the trained model (`iris_model.joblib`) is saved.        |

---

## Run locally

Requires Python 3.10+ (developed on 3.12 / 3.14).

```bash
# 1. (Recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the pinned dependencies
pip install -r requirements.txt

# 3. Train the model — prints accuracy + a per-species report,
#    and saves models/iris_model.joblib
python train.py

# 4. Predict a species. With no arguments it uses a built-in example:
python predict.py

#    Or pass your own 4 measurements in cm, in this order:
#    sepal_length sepal_width petal_length petal_width
python predict.py 6.0 2.7 5.1 1.6
```

---

## Run with Docker

No local Python needed — just Docker.

```bash
# Build the image (run from inside this iris/ folder)
docker build -t iris .

# Train the model (the default command).
# The -v flag MOUNTS your host's models/ folder into the container so the
# trained model PERSISTS on your machine after the container exits.
docker run -v $(pwd)/models:/app/models iris

# Predict using the model you just trained and saved to the mounted folder.
# (Override the default command with your own.)
docker run -v $(pwd)/models:/app/models iris python predict.py 6.0 2.7 5.1 1.6
```

> **Why the `-v` mount?** Without it, the model is saved *inside* the container
> and disappears when the container is removed. Mounting `models/` writes the
> file to your host folder so you can train once and predict many times.

---

## How it works (the ML steps)

1. **Load** the Iris dataset bundled with scikit-learn (150 flowers, 3 species).
2. **Split** into a training set (80%) and a test set (20%). The model learns
   from the training set and is judged on the *unseen* test set — that's how we
   know it generalizes instead of just memorizing.
3. **Train** a `RandomForestClassifier` (an ensemble of decision trees that
   vote) on the training data.
4. **Evaluate** with accuracy and a per-species precision/recall report.
5. **Save** the trained model with `joblib` so it can be reused without
   retraining.
6. **Predict** species for brand-new measurements in `predict.py`.

Every step is commented in detail in `train.py` and `predict.py` — read them
top to bottom; they're written to teach.
