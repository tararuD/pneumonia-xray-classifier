import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

import classic
from data import CLASSES, new_split, official_split


def show_results(name, truth, chances):
    """Print the scores and save the confusion matrix."""
    answers = (chances > 0.5).astype(int)
    print(classification_report(truth, answers, labels=[0, 1], target_names=CLASSES, digits=3))

    Path("results").mkdir(exist_ok=True)
    picture = ConfusionMatrixDisplay.from_predictions(
        truth, answers, labels=[0, 1], display_labels=CLASSES, cmap="Blues", colorbar=False)
    picture.ax_.set(title=name.upper(), xlabel="Answer of the model", ylabel="Real answer")
    picture.figure_.savefig(f"results/{name}.png", dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Train a model and test it")
    parser.add_argument("model", choices=["knn", "svm", "mlp", "cnn"])
    parser.add_argument("--data", default="data/chest_xray")
    parser.add_argument("--epochs", type=int, help="only for mlp and cnn")
    args = parser.parse_args()

    name = args.model
    Path("models").mkdir(exist_ok=True)
    if name in ["knn", "svm"]:
        parts = official_split(args.data)
        model = classic.train(name, *parts["train"])
        joblib.dump(model, f"models/{name}.joblib")
        chances = classic.predict(model, parts["test"][0])
    else:
        import networks
        parts = new_split(args.data)
        model = networks.train(name, parts, args.epochs)
        model.save(f"models/{name}.keras")
        chances = networks.predict(name, model, parts["test"][0])

    show_results(name, parts["test"][1], chances)


if __name__ == "__main__":
    main()
