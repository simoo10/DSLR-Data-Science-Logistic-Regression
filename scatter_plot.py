import sys
import matplotlib.pyplot as plt
import pandas as pd


def find_most_similar_features(df):
    features = df.select_dtypes(include="number").drop(
        columns=["Index"],
        errors="ignore",
    )
    correlations = features.corr()

    best_pair = None
    best_correlation = -1

    for first_position, first_feature in enumerate(features.columns):
        for second_feature in features.columns[first_position + 1:]:
            correlation = correlations.loc[first_feature, second_feature]

            if pd.notna(correlation) and abs(correlation) > best_correlation:
                best_correlation = abs(correlation)
                best_pair = (first_feature, second_feature)

    return best_pair, correlations.loc[best_pair[0], best_pair[1]]


def main():
    filename = sys.argv[1] if len(sys.argv) == 2 else "dataset_train.csv"
    df = pd.read_csv(filename)

    pair, correlation = find_most_similar_features(df)
    first_feature, second_feature = pair
    points = df[[first_feature, second_feature]].dropna()

    print("Most similar features:", first_feature, "and", second_feature)
    print("Correlation:", correlation)

    plt.scatter(points[first_feature], points[second_feature], alpha=0.5)
    plt.xlabel(first_feature)
    plt.ylabel(second_feature)
    plt.title(f"{first_feature} and {second_feature}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()