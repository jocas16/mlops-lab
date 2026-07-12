from sklearn.datasets import load_iris
import pandas as pd


def load_data():
    """
    Carga el dataset Iris y lo devuelve como un DataFrame.
    
    Returns
    ---------------
    pd.DataFrame
        Iris dataset.
    """
    iris = load_iris()

    df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )

    df["target"] = iris.target

    return df