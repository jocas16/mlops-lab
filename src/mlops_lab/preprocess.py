from sklearn.model_selection import train_test_split
import pandas as pd
from mlops_lab.config import RANDOM_ESTATE, TEST_SIZE


def preprocess_data(df: pd.DataFrame):

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_ESTATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test