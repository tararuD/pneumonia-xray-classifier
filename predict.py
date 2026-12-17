import argparse

import joblib

import classic


def main():
    parser = argparse.ArgumentParser(description="Test one X-ray")
    parser.add_argument("image")
    parser.add_argument("--model", default="mlp", choices=["knn", "svm", "mlp", "cnn"])
    args = parser.parse_args()

    if args.model in ["knn", "svm"]:
        model = joblib.load(f"models/{args.model}.joblib")
        chance = classic.predict(model, [args.image])[0]
    else:
        import keras
        import networks
        model = keras.models.load_model(f"models/{args.model}.keras")
        chance = networks.predict(args.model, model, [args.image])[0]

    print(f"Chance of pneumonia: {chance:.0%}")


if __name__ == "__main__":
    main()
