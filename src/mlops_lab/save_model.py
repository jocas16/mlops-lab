from pathlib import Path
import joblib


def save_model(model):

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "iris_model.joblib"
    
    joblib.dump(
        model,
        model_path,
    )

    print(f"Modelo guardado en {model_path}")