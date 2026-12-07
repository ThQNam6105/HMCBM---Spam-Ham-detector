"""
Build models/model_report.json: detailed test-set evaluation of the 3 models shown in
the "Phân tích nâng cao" (advanced analysis) section of the demo.

The official split is reproduced exactly as in the training notebooks:
    spamassassin_preprocessed.csv -> text_no_stopwords
    train_test_split(test_size=0.2, random_state=42, stratify=label)  -> 4,939 train / 1,235 test
and checked against the training matrix stored inside knn_model.pkl.

Usage (from the DEMO folder):
    python tools/build_model_report.py [path/to/spamassassin_preprocessed.csv]
"""

import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.tree import export_text

warnings.filterwarnings("ignore")

DEMO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DEMO_DIR)
from classifier.evidence_features import EvidenceFeatures, register_for_unpickling  # noqa: E402

MODELS_DIR = os.path.join(DEMO_DIR, "models")
DEFAULT_DATASET = os.path.join(DEMO_DIR, "..", "dataset", "spamassassin_preprocessed.csv")
MODEL_FILES = {
    "naive_bayes": "naive_bayes_model.pkl",
    "knn": "knn_model.pkl",
    "decision_tree": "decision_tree_improved.pkl",
}
NAMES = {"naive_bayes": "Naive Bayes", "knn": "K-Nearest Neighbors", "decision_tree": "Decision Tree (cải tiến)"}


def r(v, d=6):
    return None if v is None else round(float(v), d)


def downsample(x, y, n=160):
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return [r(v, 5) for v in np.asarray(x)[idx]], [r(v, 5) for v in np.asarray(y)[idx]]


def binary_metrics(y_true, y_pred, p_spam):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": r(accuracy_score(y_true, y_pred)),
        "precision": r(precision_score(y_true, y_pred, zero_division=0)),
        "recall": r(recall_score(y_true, y_pred, zero_division=0)),
        "f1": r(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": r(tn / (tn + fp)),
        "false_positive_rate": r(fp / (fp + tn)),
        "false_negative_rate": r(fn / (fn + tp)),
        "balanced_accuracy": r(balanced_accuracy_score(y_true, y_pred)),
        "mcc": r(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": r(roc_auc_score(y_true, p_spam)),
        "pr_auc": r(average_precision_score(y_true, p_spam)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_table(y_true, p_spam):
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        pred = (p_spam >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": float(t),
                     "precision": r(precision_score(y_true, pred, zero_division=0), 4),
                     "recall": r(recall_score(y_true, pred, zero_division=0), 4),
                     "f1": r(f1_score(y_true, pred, zero_division=0), 4),
                     "false_positive_rate": r(fp / (fp + tn), 4)})
    return rows


def histogram(p_spam, y_true, bins=20):
    edges = np.linspace(0, 1, bins + 1)
    return {"edges": [r(e, 3) for e in edges],
            "ham": np.histogram(p_spam[y_true == 0], bins=edges)[0].tolist(),
            "spam": np.histogram(p_spam[y_true == 1], bins=edges)[0].tolist()}


def top_words(names, scores, mask, k=15):
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(scores[idx])]
    to_item = lambda j: {"word": str(names[j]), "score": r(scores[j], 4)}
    return {"spam": [to_item(j) for j in order[::-1][:k]], "ham": [to_item(j) for j in order[:k]]}


def main():
    dataset = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET)
    register_for_unpickling()

    df = pd.read_csv(dataset)
    text = df["text_no_stopwords"].fillna("").astype(str)
    X_tr_txt, X_te_txt, y_tr_lbl, y_te_lbl = train_test_split(
        text, df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    vec = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    feature_names = vec.get_feature_names_out()
    X_train, X_test = vec.transform(X_tr_txt), vec.transform(X_te_txt)
    y_train = (y_tr_lbl.to_numpy() == "spam").astype(int)
    y_test = (y_te_lbl.to_numpy() == "spam").astype(int)

    models = {k: joblib.load(os.path.join(MODELS_DIR, f)) for k, f in MODEL_FILES.items()}

    # Sanity check: the reproduced training matrix must be the one the models were trained on
    knn_X = models["knn"]._fit_X
    assert knn_X.shape == X_train.shape and abs(knn_X - X_train).max() == 0, "train/test split does not match"
    print(f"Split reproduced: train {X_train.shape[0]}, test {X_test.shape[0]} (matches knn_model.pkl)")

    doc_freq = np.asarray((X_train > 0).sum(axis=0)).ravel()
    report = {
        "dataset": {
            "name": "SpamAssassin Public Corpus (đã tiền xử lý)",
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "test_ham": int((y_test == 0).sum()),
            "test_spam": int((y_test == 1).sum()),
            "tfidf_features": int(X_train.shape[1]),
            "split": "train_test_split(test_size=0.2, random_state=42, stratify=label)",
        },
        "models": {},
    }

    for key, model in models.items():
        spam_col = list(model.classes_).index("spam")
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            proba = model.predict_proba(X_test)
            best = min(best, time.perf_counter() - t0)
        p_spam = proba[:, spam_col]
        y_pred = (model.predict(X_test) == "spam").astype(int)

        fpr, tpr, _ = roc_curve(y_test, p_spam)
        prec, rec, _ = precision_recall_curve(y_test, p_spam)
        roc_x, roc_y = downsample(fpr, tpr)
        pr_x, pr_y = downsample(rec, prec)
        cls = classification_report(y_test, y_pred, target_names=["ham", "spam"], output_dict=True, zero_division=0)

        entry = {
            "name": NAMES[key],
            "algorithm": type(model).__name__ if key != "decision_tree" else "Pipeline(EvidenceFeatures → DecisionTreeClassifier)",
            "metrics": binary_metrics(y_test, y_pred, p_spam),
            "per_class": {c: {m: r(cls[c][m], 4) for m in ["precision", "recall", "f1-score"]} | {"support": int(cls[c]["support"])}
                          for c in ["ham", "spam"]},
            "roc_curve": {"fpr": roc_x, "tpr": roc_y},
            "pr_curve": {"recall": pr_x, "precision": pr_y},
            "probability_histogram": histogram(p_spam, y_test),
            "thresholds": threshold_table(y_test, p_spam),
            "inference_ms_per_email": r(best / X_test.shape[0] * 1000, 4),
            "model_size_kb": r(os.path.getsize(os.path.join(MODELS_DIR, MODEL_FILES[key])) / 1024, 1),
        }

        if key == "naive_bayes":
            ratio = model.feature_log_prob_[spam_col] - model.feature_log_prob_[1 - spam_col]
            entry["params"] = {"alpha": model.alpha, "fit_prior": model.fit_prior,
                               "class_prior_ham": r(np.exp(model.class_log_prior_[1 - spam_col]), 4),
                               "class_prior_spam": r(np.exp(model.class_log_prior_[spam_col]), 4),
                               "features": int(model.n_features_in_)}
            entry["top_words"] = top_words(feature_names, ratio, doc_freq >= 20)
            entry["top_words_note"] = "log P(từ | spam) − log P(từ | ham); chỉ xét các từ xuất hiện trong ≥ 20 email huấn luyện"
        elif key == "knn":
            dist, idx = model.kneighbors(X_test)
            train_spam = (np.asarray(model.classes_[model._y]) == "spam").astype(int)
            votes = train_spam[idx].sum(axis=1)
            sim = 1 - dist
            entry["params"] = {"n_neighbors": model.n_neighbors, "metric": model.metric, "weights": model.weights,
                               "algorithm": model.algorithm, "stored_samples": int(model.n_samples_fit_),
                               "stored_spam": int(train_spam.sum()), "stored_ham": int(len(train_spam) - train_spam.sum())}
            entry["vote_distribution"] = [
                {"spam_votes": int(v), "emails": int((votes == v).sum()),
                 "actual_spam": int(((votes == v) & (y_test == 1)).sum()),
                 "actual_ham": int(((votes == v) & (y_test == 0)).sum())}
                for v in range(model.n_neighbors + 1)]
            correct = y_pred == y_test
            entry["similarity"] = {
                "mean_nearest_correct": r(sim[correct, 0].mean(), 4),
                "mean_nearest_wrong": r(sim[~correct, 0].mean(), 4) if (~correct).any() else None,
                "mean_k_neighbors": r(sim.mean(), 4),
                "histogram_nearest": {"edges": [r(e, 3) for e in np.linspace(0, 1, 21)],
                                      "counts": np.histogram(sim[:, 0], bins=np.linspace(0, 1, 21))[0].tolist()}}
        else:
            evidence, tree = model.named_steps["evidence"], model.named_steps["tree"]
            F = evidence.transform(X_test)
            entry["params"] = {"evidence_eps": evidence.eps, "evidence_cross_fit": evidence.cross_fit,
                               "criterion": tree.criterion, "max_depth": tree.max_depth,
                               "min_samples_leaf": tree.min_samples_leaf, "depth": int(tree.get_depth()),
                               "leaves": int(tree.get_n_leaves()), "tree_features": int(tree.n_features_in_)}
            entry["feature_importance"] = [{"feature": f, "importance": r(v, 4)}
                                           for f, v in zip(EvidenceFeatures.feature_names, tree.feature_importances_)]
            entry["rules"] = export_text(tree, feature_names=EvidenceFeatures.feature_names, show_weights=True, decimals=3)
            edges = np.linspace(np.floor(F[:, 2].min() * 2) / 2, np.ceil(F[:, 2].max() * 2) / 2, 25)
            entry["net_evidence_histogram"] = {"edges": [r(e, 3) for e in edges],
                                               "ham": np.histogram(F[y_test == 0, 2], bins=edges)[0].tolist(),
                                               "spam": np.histogram(F[y_test == 1, 2], bins=edges)[0].tolist()}
            entry["evidence_means"] = {cls_name: {f: r(F[y_test == c, i].mean(), 4)
                                                  for i, f in enumerate(EvidenceFeatures.feature_names)}
                                       for c, cls_name in [(0, "ham"), (1, "spam")]}
            entry["top_words"] = top_words(feature_names, evidence.log_ratio_, doc_freq >= 20)
            entry["top_words_note"] = "r_w = log P(w | spam) − log P(w | ham) mà EvidenceFeatures học; chỉ xét các từ xuất hiện trong ≥ 20 email huấn luyện"

        report["models"][key] = entry
        m = entry["metrics"]
        print(f"{key:14s} acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} cm={m['confusion_matrix']}")

    out = os.path.join(MODELS_DIR, "model_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"saved {out} ({os.path.getsize(out) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
