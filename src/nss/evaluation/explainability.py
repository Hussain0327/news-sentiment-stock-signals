"""Model explainability — SHAP values and permutation importance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from nss.ml.target import FEATURE_COLUMNS

logger = structlog.get_logger(__name__)

PLOTS_DIR = (
    Path(__file__).parent.parent.parent.parent / "artifacts" / "explainability"
).resolve()


def compute_shap_values(
    model: object,
    X: pd.DataFrame,
    model_type: str,
    max_samples: int = 500,
) -> dict:
    """Compute SHAP values for model explanations.

    Args:
        model: Trained model (sklearn Pipeline or PyTorch module).
        X: Feature matrix.
        model_type: One of 'logistic_regression', 'gradient_boosting', 'lstm', 'transformer'.
        max_samples: Max background samples for SHAP explainer.

    Returns:
        Dict with 'shap_values', 'feature_importance', 'expected_value'.
    """
    import shap

    feature_cols = [c for c in FEATURE_COLUMNS if c in X.columns]
    X_explain = X[feature_cols].fillna(0)

    if len(X_explain) > max_samples:
        X_explain = X_explain.sample(max_samples, random_state=42)

    if model_type in ("logistic_regression", "gradient_boosting"):
        return _shap_sklearn(model, X_explain, feature_cols, model_type)
    elif model_type in ("lstm", "transformer"):
        return _shap_permutation(model, X_explain, feature_cols, model_type)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def _shap_sklearn(
    pipeline: object,
    X: pd.DataFrame,
    feature_cols: list[str],
    model_type: str,
) -> dict:
    """SHAP for sklearn pipelines using appropriate explainer."""
    import shap

    # Extract the classifier from the pipeline
    clf = pipeline.named_steps["clf"]
    scaler = pipeline.named_steps["scaler"]
    X_scaled = pd.DataFrame(
        scaler.transform(X), columns=feature_cols, index=X.index,
    )

    if model_type == "gradient_boosting":
        explainer = shap.TreeExplainer(clf)
    else:
        background = shap.sample(X_scaled, min(100, len(X_scaled)))
        explainer = shap.LinearExplainer(clf, background)

    shap_values = explainer.shap_values(X_scaled)

    # Mean absolute SHAP per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    logger.info(
        "shap_computed",
        model_type=model_type,
        top_features=importance.head(5)["feature"].tolist(),
    )

    return {
        "shap_values": shap_values,
        "feature_importance": importance,
        "expected_value": (
            explainer.expected_value
            if not isinstance(explainer.expected_value, np.ndarray)
            else float(explainer.expected_value[0])
        ),
        "X_explain": X_scaled,
    }


def _shap_permutation(
    model: object,
    X: pd.DataFrame,
    feature_cols: list[str],
    model_type: str,
) -> dict:
    """Permutation-based SHAP for PyTorch models."""
    import shap
    import torch

    scaler = getattr(model, "_nss_scaler", None)

    def predict_fn(x_arr: np.ndarray) -> np.ndarray:
        if scaler is not None:
            x_arr = scaler.transform(x_arr)
        x_tensor = torch.tensor(x_arr, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            logits = model(x_tensor)
            return torch.sigmoid(logits).numpy()

    background = shap.sample(X, min(50, len(X)))
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X.iloc[:min(100, len(X))])

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    logger.info(
        "shap_permutation_computed",
        model_type=model_type,
        top_features=importance.head(5)["feature"].tolist(),
    )

    return {
        "shap_values": shap_values,
        "feature_importance": importance,
        "expected_value": float(explainer.expected_value),
        "X_explain": X.iloc[:min(100, len(X))],
    }


def compute_permutation_importance(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Compute permutation importance for any model type.

    This is model-agnostic and works by shuffling each feature and
    measuring the decrease in ROC-AUC.
    """
    from sklearn.metrics import roc_auc_score

    feature_cols = [c for c in FEATURE_COLUMNS if c in X.columns]
    X_clean = X[feature_cols].fillna(0)

    base_probs = _get_probs(model, X_clean, model_type)
    base_auc = roc_auc_score(y, base_probs) if len(set(y)) > 1 else 0.5

    results = []
    rng = np.random.RandomState(42)

    for col in feature_cols:
        decreases = []
        for _ in range(n_repeats):
            X_perm = X_clean.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            perm_probs = _get_probs(model, X_perm, model_type)
            perm_auc = (
                roc_auc_score(y, perm_probs)
                if len(set(y)) > 1
                else 0.5
            )
            decreases.append(base_auc - perm_auc)

        results.append({
            "feature": col,
            "importance_mean": np.mean(decreases),
            "importance_std": np.std(decreases),
        })

    df = pd.DataFrame(results).sort_values("importance_mean", ascending=False)
    logger.info(
        "permutation_importance_computed",
        model_type=model_type,
        top_features=df.head(5)["feature"].tolist(),
    )
    return df


def _get_probs(
    model: object,
    X: pd.DataFrame,
    model_type: str,
) -> np.ndarray:
    """Get probability predictions from any model type."""
    if model_type in ("logistic_regression", "gradient_boosting"):
        return model.predict_proba(X)[:, 1]
    else:
        import torch

        scaler = getattr(model, "_nss_scaler", None)
        X_arr = X.values.astype(np.float32)
        if scaler is not None:
            X_arr = scaler.transform(X_arr)
        x_tensor = torch.tensor(X_arr, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            logits = model(x_tensor)
            return torch.sigmoid(logits).numpy().flatten()


def plot_shap_summary(
    shap_result: dict,
    model_type: str,
    save_path: Path | None = None,
) -> Path:
    """Generate SHAP summary plot."""
    import shap

    if save_path is None:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = PLOTS_DIR / f"shap_summary_{model_type}.png"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_result["shap_values"],
        shap_result["X_explain"],
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("shap_plot_saved", path=str(save_path))
    return save_path
