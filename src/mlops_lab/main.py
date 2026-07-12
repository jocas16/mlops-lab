from mlops_lab.data_loader import load_data
from mlops_lab.explore import explore_data
from mlops_lab.preprocess import preprocess_data
from mlops_lab.train import train_model
from mlops_lab.evaluate import evaluate_model
from mlops_lab.save_model import save_model


def main():

    df = load_data()

    explore_data(df)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    model = train_model(
        X_train,
        y_train,
    )

    evaluate_model(
    model,
    X_test,
    y_test,
    )

    save_model(model)
    
    print("\n")
    print("=" * 60)
    print("MODEL")
    print("=" * 60)

    print(model)


if __name__ == "__main__":
    main()