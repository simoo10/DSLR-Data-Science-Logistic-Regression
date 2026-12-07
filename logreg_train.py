import sys
import pandas as pd
import numpy as np
import json

def sigmoid(z):
    """
    Sigmoid function: transforms any number into a probability between 0 and 1
    """
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def compute_cost(X, y, theta):
    """
    Calculate the cost (how wrong the model is)
    """
    m = len(y)
    h = sigmoid(X @ theta)   
    epsilon = 1e-15
    h = np.clip(h, epsilon, 1 - epsilon)
    
    cost = - (1/m) * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
    return cost

def compute_gradient(X, y, theta):
    """
    Calculate the gradient (the direction to update the weights)
    """
    m = len(y)
    h = sigmoid(X @ theta)
    gradient = (1/m) * (X.T @ (h - y))
    return gradient

def gradient_descent(X, y, theta, learning_rate, iterations):
    """
    Train the model using Gradient Descent
    """
    cost_history = []

    for i in range(iterations):
        grad = compute_gradient(X, y, theta)
        theta = theta - learning_rate * grad
        if i % 100 == 0:
            cost = compute_cost(X, y, theta)
            cost_history.append(cost)
            print(f"Iteration {i}: cost = {cost:.6f}")

    return theta, cost_history

def main():
    if len(sys.argv) != 2:
        print("Usage: python logreg_train.py dataset.csv")
        return
    filename = sys.argv[1]

    try:
        df = pd.read_csv(filename)
    except Exception as e:
        print(f"Error reading file: {e}")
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
    df = df[["Hogwarts House"] + features]
    means = df[features].mean()
    df[features] = df[features].fillna(means)
    X = df[features].values          
    y = df["Hogwarts House"].values 

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1
    X = (X - mean) / std

    houses = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]

    y_binary = {}

    for house in houses:
        y_binary[house] = (y == house).astype(int)
    houses = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
    all_thetas = {}
    X_bias = np.c_[np.ones(X.shape[0]), X]   # shape becomes (1251, 14)

    learning_rate = 0.1
    iterations = 1000

    for house in houses:
        print(f"\n========== Training model for {house} ==========")
        theta = np.zeros(X_bias.shape[1])
        y_house = y_binary[house]
        theta, cost_history = gradient_descent(
            X_bias, 
            y_house, 
            theta, 
            learning_rate, 
            iterations
        )
        
        all_thetas[house] = theta
    print("\nTraining finished for all houses!")
    weights_to_save = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "thetas": {house: all_thetas[house].tolist() for house in houses}
    }

    with open("weights.json", "w") as f:
        json.dump(weights_to_save, f, indent=4)

if __name__ == "__main__":
    main()