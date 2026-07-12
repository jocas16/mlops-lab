from sklearn.tree import DecisionTreeClassifier
import pandas as pd


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
)-> DecisionTreeClassifier:

    model = DecisionTreeClassifier(
        random_state=42
    )

    model.fit(X_train, y_train)

    return model