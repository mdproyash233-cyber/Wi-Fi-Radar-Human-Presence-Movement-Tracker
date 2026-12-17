import json
import os
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "mean_dbm",
    "std_dbm",
    "var_dbm",
    "min_dbm",
    "max_dbm",
    "ptp_dbm",
    "smooth_std_dbm",
    "diff_std_dbm",
]


def extract_window_features(rssi_values):
    arr = np.asarray(rssi_values, dtype=float)
    kernel = np.ones(3) / 3.0
    smoothed = np.convolve(arr, kernel, mode="same")
    first_diff = np.diff(arr) if len(arr) > 1 else np.array([0.0])

    return {
        "mean_dbm": float(np.mean(arr)),
        "std_dbm": float(np.std(arr)),
        "var_dbm": float(np.var(arr)),
        "min_dbm": float(np.min(arr)),
        "max_dbm": float(np.max(arr)),
        "ptp_dbm": float(np.ptp(arr)),
        "smooth_std_dbm": float(np.std(smoothed)),
        "diff_std_dbm": float(np.std(first_diff)),
    }


def load_real_dataset(csv_path, window_size=6):
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        raise ValueError("No Wi-Fi RSSI data found. Record live Wi-Fi samples first.")

    raw_df = pd.read_csv(csv_path)
    if not {"rssi_dbm", "label"}.issubset(raw_df.columns):
        raise ValueError("CSV must contain 'rssi_dbm' and 'label' columns.")
    if raw_df["rssi_dbm"].dropna().nunique() < 2:
        raise ValueError(
            "RSSI values are constant, so the model cannot distinguish states. "
            "Record new samples while the person is absent and present, then train again."
        )

    rows = []
    class_counts = {}
    for label, grp in raw_df.groupby("label"):
        vals = grp["rssi_dbm"].dropna().to_numpy(dtype=float)
        class_counts[str(label)] = len(vals)
        if len(vals) < window_size:
            continue
        for i in range(0, len(vals) - window_size + 1, 1):
            feat = extract_window_features(vals[i : i + window_size])
            feat["label"] = str(label)
            rows.append(feat)

    df_real = pd.DataFrame(rows)
    if df_real.empty or df_real["label"].nunique() < 2:
        raise ValueError(
            f"Record at least 2 states with >= {window_size} samples each. Current counts: {class_counts}"
        )

    return df_real, class_counts


class NumpyGaussianClassifier:
    def __init__(self, classes_, means_, vars_, priors_):
        self.classes_ = list(classes_)
        self.means_ = {k: np.asarray(v, dtype=float) for k, v in means_.items()}
        self.vars_ = {k: np.maximum(np.asarray(v, dtype=float), 1e-4) for k, v in vars_.items()}
        self.priors_ = {k: float(v) for k, v in priors_.items()}

    def predict_proba(self, X_df):
        X = np.asarray(X_df[FEATURE_COLS], dtype=float)
        log_posts = []
        for c in self.classes_:
            mu = self.means_[c]
            var = self.vars_[c]
            prior = max(self.priors_[c], 1e-9)
            log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mu) ** 2) / var, axis=1)
            log_posts.append(np.log(prior) + log_lik)

        log_mat = np.column_stack(log_posts)
        log_mat -= np.max(log_mat, axis=1, keepdims=True)
        probs = np.exp(log_mat)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict(self, X_df):
        probs = self.predict_proba(X_df)
        idx = np.argmax(probs, axis=1)
        return np.array([self.classes_[i] for i in idx], dtype=object)

    def to_dict(self):
        return {
            "classes_": self.classes_,
            "means_": {k: v.tolist() for k, v in self.means_.items()},
            "vars_": {k: v.tolist() for k, v in self.vars_.items()},
            "priors_": self.priors_,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["classes_"], d["means_"], d["vars_"], d["priors_"])


def train_and_save(csv_path="data/rssi_log.csv", model_out="data/rssi_model.json", window_size=6):
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    df, class_counts = load_real_dataset(csv_path, window_size=window_size)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(df))
    split = max(1, int(0.75 * len(df)))
    train_idx = idx[:split]
    test_idx = idx[split:] if split < len(df) else idx

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    classes = sorted(train_df["label"].unique().tolist())
    means, vars_, priors = {}, {}, {}
    total_n = len(train_df)

    for c in classes:
        sub = train_df[train_df["label"] == c][FEATURE_COLS].to_numpy(dtype=float)
        means[c] = np.mean(sub, axis=0)
        vars_[c] = np.maximum(np.var(sub, axis=0), 1e-3)
        priors[c] = len(sub) / total_n

    clf = NumpyGaussianClassifier(classes, means, vars_, priors)
    preds = clf.predict(test_df)
    acc = float(np.mean(preds == test_df["label"].to_numpy()))

    bundle = {
        "model_data": clf.to_dict(),
        "feature_cols": FEATURE_COLS,
        "window_size": window_size,
        "source": "real_windows_wifi",
        "accuracy": acc,
        "classes": classes,
        "sample_counts": class_counts,
    }
    with open(model_out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    return {
        "source": "real_windows_wifi",
        "accuracy": acc,
        "classes": classes,
        "sample_counts": class_counts,
        "model_path": model_out,
    }


def load_classifier(model_path):
    with open(model_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    clf = NumpyGaussianClassifier.from_dict(bundle["model_data"])
    bundle["model"] = clf
    return bundle
