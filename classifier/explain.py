"""
Per-email explanations shown in the "Phân tích nâng cao" section.

- Naive Bayes: contribution of each word to the spam/ham log-odds
      log P(spam|x) - log P(ham|x) = log-prior ratio + sum_j x_j * (log θ_spam,j - log θ_ham,j)
- KNN: the k nearest training emails (cosine similarity) and their labels (the vote).
- Decision Tree (improved): the 4 evidence features, the path through the tree and the
  words that contribute most to the evidence (x_j normalised to sum 1, times r_j).
"""

import numpy as np
from sklearn.preprocessing import normalize

from classifier.evidence_features import EvidenceFeatures

TOP_WORDS = 8


def _class_index(model, name):
    return [str(c).lower() for c in model.classes_].index(name)


def _top_terms(row, scores, feature_names, k=TOP_WORDS):
    """row: 1 x n sparse; scores: per-term contribution aligned with row.indices."""
    order = np.argsort(scores)
    as_item = lambda i: {"word": str(feature_names[row.indices[i]]), "value": round(float(scores[i]), 4)}
    return {
        "spam": [as_item(i) for i in order[::-1][:k] if scores[i] > 0],
        "ham": [as_item(i) for i in order[:k] if scores[i] < 0],
    }


def explain_naive_bayes(model, X, feature_names):
    s, h = _class_index(model, "spam"), _class_index(model, "ham")
    row = X.tocsr()[0]
    ratio = model.feature_log_prob_[s] - model.feature_log_prob_[h]
    contrib = row.data * ratio[row.indices]
    prior = float(model.class_log_prior_[s] - model.class_log_prior_[h])
    return {
        "type": "naive_bayes",
        "log_prior_ratio": round(prior, 4),
        "words_log_odds": round(float(contrib.sum()), 4),
        "total_log_odds": round(prior + float(contrib.sum()), 4),
        "top_words": _top_terms(row, contrib, feature_names),
    }


def explain_knn(model, X):
    dist, idx = model.kneighbors(X)
    labels = [str(model.classes_[model._y[i]]).lower() for i in idx[0]]
    neighbors = [{"rank": r + 1, "label": lab, "similarity": round(float(1 - d), 4)}
                 for r, (lab, d) in enumerate(zip(labels, dist[0]))]
    return {
        "type": "knn",
        "k": int(model.n_neighbors),
        "metric": str(model.metric),
        "spam_votes": int(sum(lab == "spam" for lab in labels)),
        "neighbors": neighbors,
    }


def explain_decision_tree(model, X, feature_names):
    evidence, tree = model.named_steps["evidence"], model.named_steps["tree"]
    F = evidence.transform(X)
    names = EvidenceFeatures.feature_names
    s = _class_index(tree, "spam")

    path = []
    t = tree.tree_
    for node in tree.decision_path(F).indices:
        if t.children_left[node] == t.children_right[node]:
            dist = t.value[node][0] / t.value[node][0].sum()
            path.append({"leaf": True, "samples": int(t.n_node_samples[node]), "prob_spam": round(float(dist[s]), 4)})
            continue
        f = int(t.feature[node])
        value, thr = float(F[0, f]), float(t.threshold[node])
        path.append({"leaf": False, "feature": names[f], "threshold": round(thr, 4),
                     "value": round(value, 4), "op": "≤" if value <= thr else ">"})

    row = normalize(X.tocsr()[0], norm="l1")
    contrib = row.data * evidence.log_ratio_[row.indices]
    return {
        "type": "decision_tree",
        "evidence": {n: round(float(v), 4) for n, v in zip(names, F[0])},
        "path": path,
        "top_words": _top_terms(row, contrib, feature_names),
    }
