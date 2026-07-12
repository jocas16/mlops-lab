import pandas as pd


def explore_data(df: pd.DataFrame) -> None:
    """
    Realiza un análisis exploratorio básico del dataset.
    """

    print("=" * 60)
    print("SHAPE")
    print("=" * 60)
    print(df.shape)

    print("\n")

    print("=" * 60)
    print("INFO")
    print("=" * 60)
    df.info()

    print("\n")

    print("=" * 60)
    print("DESCRIBE")
    print("=" * 60)
    print(df.describe())

    print("\n")

    print("=" * 60)
    print("NULL VALUES")
    print("=" * 60)
    print(df.isnull().sum())

    print("\n")

    print("=" * 60)
    print("DUPLICATED ROWS")
    print("=" * 60)
    print(df.duplicated().sum())

    print("\n")

    print("=" * 60)
    print("TARGET DISTRIBUTION")
    print("=" * 60)
    print(df["target"].value_counts())