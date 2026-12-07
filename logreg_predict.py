import sys
import pandas as pd
import numpy as np
import json

def main():
    if len(sys.argv) != 3:
        print("Usage: python logreg_predict.py dataset_test.csv weights.json")
        return

    dataset_file = sys.argv[1]
    weights_file = sys.argv[2]

    try:
        with open(weights_file, "r") as f:
            weights = json.load(f)
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    mean = np.array(weights["mean"])
    std = np.array(weights["std"])
    thetas = {house: np.array(theta) for house, theta in weights["thetas"].items()}

    try:
        df = pd.read_csv(dataset_file)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    features = [
        "Arithmancy",
        "Astronomy",
        "Herbology",
        "Defense Against the Dark Arts",
        "Divination",
        "Muggle Studies",
        "Ancient Runes",
        "History of Magic",
        "Transfiguration",
        "Potions",
        "Care of Magical Creatures",
        "Charms",
        "Flying"
    ]

    df_features = df[features].copy()
    df_features = df_features.fillna(pd.Series(mean, index=features))

    X = df_features.values
    X = (X - mean) / std
    X_bias = np.c_[np.ones(X.shape[0]), X]   # shape (1600, 14)
    houses = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
    probabilities = {}
    for house in houses:
        theta = thetas[house]
        z = X_bias @ theta
        h = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        probabilities[house] = h
    predictions = []

    for i in range(len(X)):
        student_probs = {house: probabilities[house][i] for house in houses}
        best_house = max(student_probs, key=student_probs.get)
        predictions.append(best_house)
    result = pd.DataFrame({
        "Index": df["Index"],
        "Hogwarts House": predictions
    })
    result.to_csv("houses.csv", index=False)
    print("\nPredictions saved to houses.csv")


if __name__ == "__main__":
    main()