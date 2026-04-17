import os
import sys
import time
import argparse
import warnings
import numpy as np
import joblib
import cv2
from pathlib import Path
from collections import Counter

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# Add project root to path so processing.py is importable
sys.path.insert(0, str(Path(__file__).parent))
from processing import preprocess_image, segment_leaf, segment_disease_spots, extract_features

MODEL_PATH   = Path(__file__).parent / "model_weights.joblib"
FEATURE_KEYS = [
    "hsv_h_mean", "hsv_s_mean", "hsv_v_mean",
    "hsv_h_std",  "hsv_s_std",  "hsv_v_std",
    "lab_l_mean", "lab_a_mean", "lab_b_mean",
    "lab_l_std",  "lab_a_std",  "lab_b_std",
    "glcm_contrast", "glcm_correlation", "glcm_energy", "glcm_homogeneity",
    "infected_area_pct", "spot_density", "spot_count", "avg_circularity",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

BG     = "#0a0f0a"
GREEN  = "#4ade80"
TEXT   = "#e2e8e2"
MUTED  = "#6b7d6b"


# Feature Extraction

def extract_from_path(img_path: Path) -> np.ndarray | None:

    try:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            return None
        # Resize large images for speed
        h, w = img_bgr.shape[:2]
        scale = min(512 / max(h, w), 1.0)
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

        enhanced, gray, denoised = preprocess_image(img_bgr)
        leaf_mask, _             = segment_leaf(img_bgr)
        spot_mask, _             = segment_disease_spots(img_bgr, leaf_mask)
        feats                    = extract_features(img_bgr, leaf_mask, spot_mask)

        return np.array([feats.get(k, 0.0) for k in FEATURE_KEYS], dtype=np.float32)
    except Exception:
        return None


# Data Loading

def load_dataset(data_root: Path, max_per_class: int = 0) -> tuple[np.ndarray, np.ndarray, list]:

    class_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]

    if not class_names:
        raise FileNotFoundError(
            f"No class sub folders found in '{data_root}'.\n"
            "Run  python dataset_download.py  first."
        )

    print(f"\n  Found {len(class_names)} classes: {', '.join(class_names)}")

    X_all, y_all = [], []

    for label_idx, class_dir in enumerate(class_dirs):
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        if max_per_class:
            rng = np.random.default_rng(42)
            images = list(rng.choice(images, min(max_per_class, len(images)), replace=False))  # type: ignore

        print(f"  [{label_idx+1}/{len(class_dirs)}] {class_dir.name}: {len(images)} images", flush=True)

        ok = fail = 0
        for img_path in images:
            vec = extract_from_path(img_path)
            if vec is not None:
                X_all.append(vec)
                y_all.append(label_idx)
                ok += 1
            else:
                fail += 1

        print(f"      → extracted {ok}, failed {fail}")

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int32)
    return X, y, class_names


# Model Building

def build_pipeline(model_type: str = "voting") -> Pipeline:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    if model_type == "rf":
        clf = rf
    elif model_type == "gb":
        clf = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
        )
    elif model_type == "svm":
        clf = SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        )
    else:  # voting ensemble
        gb = GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42
        )
        svm = SVC(
            kernel="rbf", C=10, gamma="scale",
            probability=True, class_weight="balanced", random_state=42
        )
        clf = VotingClassifier(
            estimators=[("rf", rf), ("gb", gb), ("svm", svm)],
            voting="soft",
            n_jobs=-1,
        )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    clf),
    ])


# Evaluation

def evaluate(pipeline: Pipeline, X: np.ndarray, y: np.ndarray, class_names: list):
    print("\n  Running 5-fold stratified cross-validation …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=["accuracy", "f1_weighted", "f1_macro"],
        n_jobs=-1,
    )
    print(f"\n  Cross-Validation Results")
    print(f" Accuracy {scores['test_accuracy'].mean()*100:.2f}% +/- {scores['test_accuracy'].std()*100:.2f}% ")
    print(f" F1 (weighted) {scores['test_f1_weighted'].mean()*100:.2f}% +/- {scores['test_f1_weighted'].std()*100:.2f}% ")
    print(f" F1 (macro) {scores['test_f1_macro'].mean()*100:.2f}% +/- {scores['test_f1_macro'].std()*100:.2f}% ")
    return scores


def plot_confusion_matrix(pipeline: Pipeline, X: np.ndarray, y: np.ndarray,
                          class_names: list, out_path: Path):
    from sklearn.model_selection import cross_val_predict
    y_pred = cross_val_predict(pipeline, X, y, cv=5)
    cm = confusion_matrix(y, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels([c.replace("_", "\n") for c in class_names],
                       color=TEXT, fontsize=8)
    ax.set_yticklabels([c.replace("_", " ") for c in class_names],
                       color=TEXT, fontsize=8)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=9)
    ax.set_ylabel("True",      color=MUTED, fontsize=9)
    ax.set_title("Confusion Matrix (5-fold CV)", color=GREEN, fontsize=11,
                 fontweight="bold", fontfamily="monospace")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="black" if val > 0.5 else TEXT, fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Confusion matrix saved → {out_path}")


def plot_feature_importance(pipeline: Pipeline, class_names: list, out_path: Path):
    clf = pipeline.named_steps["clf"]
    rf_clf = None
    if hasattr(clf, "feature_importances_"):
        rf_clf = clf
    elif hasattr(clf, "estimators_"):
        for item in clf.estimators_:
            # Unpack if it's a tuple, otherwise use directly
            est = item[1] if isinstance(item, tuple) and len(item) == 2 else item
            if hasattr(est, "feature_importances_"):
                rf_clf = est
                break
    if rf_clf is None:
        return

    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_feats = [FEATURE_KEYS[i].replace("_", " ") for i in indices]
    sorted_imp   = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    bars = ax.barh(sorted_feats[::-1], sorted_imp[::-1],
                   color=GREEN, alpha=0.8, edgecolor="#111811")
    ax.set_xlabel("Importance", color=MUTED)
    ax.set_title("Feature Importances (Random Forest)", color=GREEN,
                 fontsize=11, fontweight="bold", fontfamily="monospace")
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2e1e")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Feature importance saved → {out_path}")


# Main

def main():
    parser = argparse.ArgumentParser(description="Train LeafScan sklearn classifier")
    parser.add_argument("--data-root",      default="data",   help="Unified dataset root")
    parser.add_argument("--max-per-class",  type=int, default=0,
                        help="Cap images per class (0 = all)")
    parser.add_argument("--model",          default="voting",
                        choices=["voting", "rf", "gb", "svm"],
                        help="Classifier type")
    parser.add_argument("--no-eval",        action="store_true",
                        help="Skip cross-validation (faster)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    plots_dir = Path(__file__).parent / "training_plots"
    plots_dir.mkdir(exist_ok=True)

    print("\n══ LeafScan Sklearn Training Pipeline ══")
    print(f"  Dataset   : {data_root.resolve()}")
    print(f"  Model     : {args.model}")
    print(f"  Max/class : {'all' if not args.max_per_class else args.max_per_class}")

    # Load features
    t0 = time.time()
    X, y, class_names = load_dataset(data_root, args.max_per_class)
    print(f"\n  Dataset loaded: {X.shape[0]} samples × {X.shape[1]} features  "
          f"({time.time()-t0:.1f}s)")
    print(f"  Class distribution: {dict(Counter(class_names[i] for i in y))}")

    # Build pipeline
    pipeline = build_pipeline(args.model)

    # Cross-validate
    if not args.no_eval:
        evaluate(pipeline, X, y, class_names)
        plot_confusion_matrix(pipeline, X, y, class_names,
                              plots_dir / "confusion_matrix.png")

    # Final fit on full dataset
    print("\n  Fitting final model on full dataset …")
    t1 = time.time()
    pipeline.fit(X, y)
    print(f"  Training complete ({time.time()-t1:.1f}s)")

    # Feature importance plot
    plot_feature_importance(pipeline, class_names, plots_dir / "feature_importance.png")

    # Save
    payload = {
        "pipeline":    pipeline,
        "class_names": class_names,
        "feature_keys": FEATURE_KEYS,
    }
    joblib.dump(payload, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"\n  Model saved -> {MODEL_PATH}  ({size_mb:.1f} MB)")
    print(f"  Classes: {class_names}")


if __name__ == "__main__":
    main()
