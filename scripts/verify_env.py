"""Stage 1 verification script: checks Python version and core ML/API dependencies."""

import importlib
import sys

REQUIRED_PACKAGES = [
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("sklearn", "Scikit-learn"),
    ("xgboost", "XGBoost"),
    ("imblearn", "Imbalanced-learn"),
    ("shap", "SHAP"),
    ("mlflow", "MLflow"),
    ("fastapi", "FastAPI"),
    ("uvicorn", "Uvicorn"),
    ("pytest", "Pytest"),
]


def main() -> int:
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print("-" * 50)

    missing = []
    for module_name, display_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"[OK]      {display_name:<18} {version}")
        except ImportError as exc:
            print(f"[MISSING] {display_name:<18} ({exc})")
            missing.append(display_name)

    print("-" * 50)
    if missing:
        print(f"Setup incomplete. Missing packages: {', '.join(missing)}")
        return 1

    print("All Stage 1 packages are installed and ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
