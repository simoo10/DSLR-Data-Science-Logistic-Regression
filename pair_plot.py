import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
NON_FEATURE_COLUMNS = {
    "Index",
    "Hogwarts House",
    "First Name",
    "Last Name",
    "Birthday",
    "Best Hand",
}


def get_features(df):
    return [
        column
        for column in df.select_dtypes(include="number").columns
        if column not in NON_FEATURE_COLUMNS
    ]


def calculate_separation_scores(df, features):
    scores = {}

    for feature in features:
        house_means = df.groupby("Hogwarts House")[feature].mean()
        overall_std = df[feature].std()

        if pd.notna(overall_std) and overall_std != 0:
            scores[feature] = house_means.std() / overall_std

    return scores


def choose_features(df, features, separation_scores):
    selected = []
    ordered_features = sorted(
        features,
        key=lambda feature: separation_scores.get(feature, 0),
        reverse=True,
    )
    correlations = df[features].corr().abs()

    for feature in ordered_features:
        if all(correlations.loc[feature, other] < 0.9 for other in selected):
            selected.append(feature)

    return selected


def main():
    filename = sys.argv[1] if len(sys.argv) == 2 else "dataset_train.csv"
    df = pd.read_csv(filename)
    df = df[df["Hogwarts House"].isin(HOUSES)]
    features = get_features(df)

    if not features:
        raise ValueError("No numeric course features were found.")

    plot_data = df[["Hogwarts House"] + features].dropna()
    separation_scores = calculate_separation_scores(plot_data, features)
    selected_features = choose_features(
        plot_data,
        features,
        separation_scores,
    )

    print("Features with the strongest separation between houses:")
    for feature in sorted(
        separation_scores,
        key=separation_scores.get,
        reverse=True,
    ):
        print(f"{feature}: {separation_scores[feature]:.4f}")

    print("\nSuggested features for logistic regression:")
    print(", ".join(selected_features))

    sns.pairplot(
        plot_data,
        vars=features,
        hue="Hogwarts House",
        hue_order=HOUSES,
        corner=True,
        diag_kind="hist",
        plot_kws={"alpha": 0.5, "s": 15},
        height=1.8
    )
    fig = plt.gcf()
    for ax in fig.axes:
        ax.set_xlabel(ax.get_xlabel(), fontsize=8)
        ax.set_ylabel(ax.get_ylabel(), fontsize=8)
        ax.tick_params(labelsize=7)
    fig.text(
        0.5,
        0.01,
        "Pair Plot of Selected Features",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()


if __name__ == "__main__":
    main()