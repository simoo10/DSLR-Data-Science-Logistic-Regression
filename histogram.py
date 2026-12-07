import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    filename = sys.argv[1] if len(sys.argv) == 2 else "dataset_train.csv"
    df = pd.read_csv(filename)

    bins = 20
    courses = [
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
    figure, axes = plt.subplots(5, 3, figsize=(18, 24))
    axes = axes.ravel()
    homogeneity_scores = {}

    for position, course in enumerate(courses):
        axis = axes[position]
        gryffindor = df[df["Hogwarts House"] == "Gryffindor"][course].dropna()
        hufflepuff = df[df["Hogwarts House"] == "Hufflepuff"][course].dropna()
        ravenclaw = df[df["Hogwarts House"] == "Ravenclaw"][course].dropna()
        slytherin = df[df["Hogwarts House"] == "Slytherin"][course].dropna()

        house_scores = [gryffindor, hufflepuff, ravenclaw, slytherin]
        all_scores = pd.concat(house_scores)
        bin_edges = np.linspace(all_scores.min(), all_scores.max(), bins + 1)
        distributions = []

        for scores in house_scores:
            counts, _ = np.histogram(scores, bins=bin_edges)
            distributions.append(counts / counts.sum())

        differences = []
        for first in range(4):
            for second in range(first + 1, 4):
                differences.append(
                    np.abs(distributions[first] - distributions[second]).sum()
                )

        homogeneity_scores[course] = sum(differences) / len(differences)

        axis.hist(
            gryffindor,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Gryffindor",
        )
        axis.hist(
            hufflepuff,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Hufflepuff",
        )
        axis.hist(
            ravenclaw,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Ravenclaw",
        )
        axis.hist(
            slytherin,
            bins=bin_edges,
            density=True,
            alpha=0.5,
            label="Slytherin",
        )

        axis.set_title(course, fontsize=10)
        axis.set_xlabel("Score", fontsize=9)
        axis.set_ylabel("Probability density", fontsize=8)
        axis.legend(fontsize=7)
    for unused_axis in axes[len(courses):]:
        unused_axis.set_visible(False)

    most_homogeneous = min(
        homogeneity_scores,
        key=homogeneity_scores.get,
    )
    print("Most homogeneous course:", most_homogeneous)
    print("Homogeneity score:", homogeneity_scores[most_homogeneous])
    print("\nCourses from most to least homogeneous:")
    for course, score in sorted(
        homogeneity_scores.items(),
        key=lambda item: item[1],
    ):
        print(f"{course}: {score:.6f}")

    figure.subplots_adjust(hspace=0.55, wspace=0.30)
    plt.show()



if __name__ == "__main__":
    main()