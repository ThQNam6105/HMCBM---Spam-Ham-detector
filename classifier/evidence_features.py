"""
EvidenceFeatures transformer used by the improved Decision Tree
(models/decision_tree_improved.pkl).

The improved model is a scikit-learn Pipeline:
    TF-IDF vector -> EvidenceFeatures -> DecisionTreeClassifier

For every term w, learned on the training set:
    r_w = log P(w | spam) - log P(w | ham)   (P computed on per-class TF-IDF mass)
For every email, with x = L1-normalised TF-IDF vector (weights sum to 1):
    spam_evidence   = sum_w x_w * max(r_w, 0)
    ham_evidence    = sum_w x_w * max(-r_w, 0)
    net_evidence    = spam_evidence - ham_evidence
    spam_word_share = share of the weight on spam-leaning terms

This class must stay identical to the one defined in the training notebook
(hmcbm-06-decision-tree.ipynb, CELL 20). The pickle was saved from a notebook,
so it refers to the class as ``__main__.EvidenceFeatures``;
``register_for_unpickling()`` makes that name resolvable before loading.
"""

import sys

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize


class EvidenceFeatures(BaseEstimator, TransformerMixin):

    feature_names = [
        "spam_evidence",
        "ham_evidence",
        "net_evidence",
        "spam_word_share"
    ]

    def __init__(self, eps=0.01, cross_fit=5, random_state=42):
        self.eps = eps
        self.cross_fit = cross_fit
        self.random_state = random_state

    def _log_ratio(self, X, y):
        spam_mass = np.asarray(X[y == "spam"].sum(axis=0)).ravel() + self.eps
        ham_mass = np.asarray(X[y == "ham"].sum(axis=0)).ravel() + self.eps
        return (
            np.log(spam_mass / spam_mass.sum())
            - np.log(ham_mass / ham_mass.sum())
        )

    @staticmethod
    def _evidence(X, log_ratio):
        X_l1 = normalize(X, norm="l1")
        spam_ev = X_l1 @ np.maximum(log_ratio, 0)
        ham_ev = X_l1 @ np.maximum(-log_ratio, 0)
        share = X_l1 @ (log_ratio > 0).astype(float)
        return np.column_stack([spam_ev, ham_ev, spam_ev - ham_ev, share])

    def fit(self, X, y):
        self.log_ratio_ = self._log_ratio(X, np.asarray(y))
        return self

    def transform(self, X):
        return self._evidence(X, self.log_ratio_)

    def fit_transform(self, X, y):
        y = np.asarray(y)
        self.fit(X, y)

        if not self.cross_fit:
            return self.transform(X)

        features = np.zeros((X.shape[0], len(self.feature_names)))
        folds = StratifiedKFold(
            n_splits=self.cross_fit,
            shuffle=True,
            random_state=self.random_state
        )
        for fit_idx, out_idx in folds.split(X, y):
            features[out_idx] = self._evidence(
                X[out_idx],
                self._log_ratio(X[fit_idx], y[fit_idx])
            )
        return features

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names)


def register_for_unpickling():
    """Expose EvidenceFeatures as ``__main__.EvidenceFeatures`` for joblib.load.

    Works whatever the entry point is (python app.py, run.py, test_app.py,
    a WSGI server or Vercel), because the class is attached to the module that
    is currently running as ``__main__``.
    """
    main_module = sys.modules.get("__main__")
    if main_module is not None and not hasattr(main_module, "EvidenceFeatures"):
        setattr(main_module, "EvidenceFeatures", EvidenceFeatures)
