"""
train_classifier.py
====================
Train a scikit-learn RandomForest classifier on the
Monk Skin Tone (MST) Scale dataset to predict skin tone class (1–10).

Dataset:
  Google Monk Skin Tone Scale dataset
  https://skintone.google/get-started
  CSV columns expected: r, g, b, mst_class  (integers)

Usage:
  python train_classifier.py --data monk_skin_tone.csv
"""

import argparse, joblib, logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import colorsys

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# ── Monk Skin Tone Scale reference values (used to generate synthetic data) ──
MST_REFERENCES = {
    1:  (246,237,228), 2:  (243,231,219), 3:  (247,234,208),
    4:  (234,218,186), 5:  (215,189,150), 6:  (160,120, 80),
    7:  (130, 92, 67), 8:  ( 96, 65, 52), 9:  ( 58, 49, 42),
    10: ( 41, 36, 32),
}


def extract_features(r, g, b):
    """
    9-dimensional feature vector from RGB skin colour.
    Features: R, G, B, H°, S%, V%, brightness, redness, (R-G)
    """
    h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    brightness = 0.299*r + 0.587*g + 0.114*b
    return [r, g, b, h*360, s*100, v*100, brightness, r-b, r-g]


def load_or_generate_data(csv_path: str = None):
    """
    Load real MST dataset CSV, or generate augmented synthetic data
    from the 10 MST reference anchor colours.
    """
    if csv_path and Path(csv_path).exists():
        logger.info("Loading dataset from %s", csv_path)
        df = pd.read_csv(csv_path)
        assert {'r','g','b','mst_class'}.issubset(df.columns), \
            "CSV must have columns: r, g, b, mst_class"
    else:
        logger.warning("No CSV found — generating synthetic dataset from MST anchors.")
        logger.warning("For best accuracy, use the real Monk Skin Tone Scale dataset.")
        rows = []
        rng = np.random.default_rng(42)
        for mst_class, (r0, g0, b0) in MST_REFERENCES.items():
            # Augment each anchor with Gaussian noise to simulate variation
            n_samples = 300
            noise = rng.normal(0, 8, (n_samples, 3))
            for dr, dg, db in noise:
                r = int(np.clip(r0 + dr, 0, 255))
                g = int(np.clip(g0 + dg, 0, 255))
                b = int(np.clip(b0 + db, 0, 255))
                rows.append({'r':r,'g':g,'b':b,'mst_class':mst_class})
        df = pd.DataFrame(rows)
        logger.info("Synthetic dataset: %d samples, %d classes", len(df), df['mst_class'].nunique())

    return df


def build_features(df):
    X = np.array([extract_features(row.r, row.g, row.b) for _, row in df.iterrows()])
    y = df['mst_class'].values
    return X, y


def train(csv_path=None):
    df = load_or_generate_data(csv_path)
    X, y = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalise
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Model comparison ──────────────────────────────────────────────────
    models = {
        'RandomForest':        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'GradientBoosting':    GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
        'SVM (RBF)':           SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
    }

    best_model, best_score, best_name = None, 0, ''
    for name, clf in models.items():
        cv_scores = cross_val_score(clf, X_train_s, y_train, cv=5, scoring='accuracy')
        logger.info("%s — CV accuracy: %.3f ± %.3f", name, cv_scores.mean(), cv_scores.std())
        if cv_scores.mean() > best_score:
            best_score  = cv_scores.mean()
            best_model  = clf
            best_name   = name

    logger.info("Best model: %s (CV acc=%.3f)", best_name, best_score)

    # ── Final training ────────────────────────────────────────────────────
    best_model.fit(X_train_s, y_train)
    test_acc = best_model.score(X_test_s, y_test)
    logger.info("Test accuracy: %.3f", test_acc)

    y_pred = best_model.predict(X_test_s)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred,
                                target_names=[f"MST {i}" for i in range(1,11)],
                                labels=list(range(1,11))))

    # ── Save ──────────────────────────────────────────────────────────────
    clf_path    = MODEL_DIR / "tone_classifier.pkl"
    scaler_path = MODEL_DIR / "tone_scaler.pkl"
    joblib.dump(best_model, clf_path)
    joblib.dump(scaler,     scaler_path)
    logger.info("Saved classifier → %s", clf_path)
    logger.info("Saved scaler     → %s", scaler_path)

    return best_model, scaler, test_acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None,
                        help='Path to Monk Skin Tone CSV (r,g,b,mst_class)')
    args = parser.parse_args()
    train(args.data)
