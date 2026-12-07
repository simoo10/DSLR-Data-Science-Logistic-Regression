import sys
import pandas as pd
from pandas.api.types import is_numeric_dtype



def calculate_count(column):
    count = 0
    for value in column:
            if pd.notna(value) and value != "":
                count += 1
    return count


def calculate_mean(column, count):
    total = 0
    if count == 0:
        return 0
    for value in column:
        if pd.notna(value) and value != "":
            total += value
    mean = total / count
    return mean


def calculate_std(column, count,mean):
    total = 0
    for value in column:
        if pd.notna(value) and value != "":
            help = (value - mean) *  (value - mean)
            total += help
    std = total/count
    return std ** 0.5


def calculate_min(column):
    min = None
    for value in column:
        if pd.notna(value) and value != "":
            if min == None or min > value:
                min = value
    return min

def calculate_max(column):
    max = None
    for value in column:
        if pd.notna(value) and value != "":
            if max == None or max < value:
                max = value
    return max


def calculate_percentile(column, percentile, count):
    if percentile == 50:
        if count % 2 == 0:
            mid1 = count // 2 - 1
            mid2 = count // 2
            return (column.iloc[mid1] + column.iloc[mid2]) / 2
        else:
            mid = count // 2
            return column.iloc[mid]
    if percentile == 25:
        if count % 4 == 0:
            mid1 = count // 4 - 1
            mid2 = count // 4
            return (column.iloc[mid1] + column.iloc[mid2]) / 2
        mid = count // 4
        return column.iloc[mid]
    if percentile == 75:
        if count % 4 == 0:
            mid1 = (count * 3) // 4 - 1
            mid2 = (count * 3) // 4
            return (column.iloc[mid1] + column.iloc[mid2]) / 2
        mid = (count * 3) // 4
        return column.iloc[mid]

def print_statistics(df):
    columns = []

    for column_name in df.columns:
        if is_numeric_dtype(df[column_name]) and column_name != "Index":
            columns.append(column_name)

    results = {}

    for column_name in columns:
        column = df[column_name].dropna().sort_values().reset_index(drop=True)

        count = calculate_count(column)
        mean = calculate_mean(column, count)

        results[column_name] = {
            "Count": count,
            "Mean": mean,
            "Std": calculate_std(column, count, mean),
            "Min": calculate_min(column),
            "25%": calculate_percentile(column, 25, count),
            "50%": calculate_percentile(column, 50, count),
            "75%": calculate_percentile(column, 75, count),
            "Max": calculate_max(column),
        }

    print(f"{'':<8}", end="")

    for column_name in columns:
        print(f"{column_name:>28}", end="")

    print()

    row_names = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]

    for row_name in row_names:
        print(f"{row_name:<8}", end="")

        for column_name in columns:
            value = results[column_name][row_name]
            print(f"{value:>28.6f}", end="")

        print()


def main():
    if len(sys.argv) != 2:
        print("Usage: python describe.py dataset.csv")
        return

    filename = sys.argv[1]

    try:
        df = pd.read_csv(filename)
    except Exception as e:
        print(f"Error: {e}")
        return

    print_statistics(df)

if __name__ == "__main__":
    main()