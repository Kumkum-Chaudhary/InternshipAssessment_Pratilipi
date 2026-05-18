"""
evaluate.py
-----------
Evaluation metrics for the recommendation system.

Metrics used
------------
HitRate@K  : fraction of test users for whom at least one ground-truth
             item appeared in the top-K recommendations.
Precision@K: fraction of recommended items that are relevant.
Recall@K   : fraction of relevant items that were recommended.

These are standard top-K ranking metrics used in academic and industry
recommendation system evaluation (cf. Herlocker et al. 2004).
"""

import numpy as np
import pandas as pd
from typing import Callable


def hit_rate_at_k(recommended: list, relevant: set, k: int) -> float:
    """Return 1.0 if any of the top-k recommendations are relevant, else 0.0."""
    return float(len(set(recommended[:k]) & relevant) > 0)


def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """Fraction of top-k recommendations that are relevant."""
    if k == 0:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """Fraction of relevant items found in top-k recommendations."""
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def evaluate_sequential_recommender(
    recommender,
    train_interactions: pd.DataFrame,
    test_interactions: pd.DataFrame,
    chapters: pd.DataFrame,
    k: int = 5,
) -> dict:
    """
    Evaluate the sequential recommender on held-out users.

    Strategy
    --------
    For each test user:
      - Ground truth = set of books they interacted with in test set.
      - Prediction   = set of books in their next-chapter recommendations.

    We evaluate at the book level (did we recommend content from a book
    the user actually engaged with?) because the sequential model's goal
    is to keep users reading books they've already started.

    Parameters
    ----------
    recommender       : a fitted SequentialRecommender
    train_interactions: interactions used to fit the recommender (with seq_no)
    test_interactions : held-out interactions
    chapters          : full chapters catalogue
    k                 : cut-off rank

    Returns
    -------
    dict with keys: hit_rate, precision, recall, n_users_evaluated
    """
    test_users = test_interactions["user_id"].unique()

    hit_rates, precisions, recalls = [], [], []
    n_evaluated = 0

    for user_id in test_users:
        # Ground truth: books this user read in the test set
        true_books = set(test_interactions[test_interactions["user_id"] == user_id]["book_id"].tolist())

        # Recommendation: next-chapter books predicted for this user
        recs = recommender.recommend(user_id, top_k=k)
        if recs.empty:
            continue  # skip cold-start users for this metric

        pred_books = list(recs["book_id"])

        hit_rates.append(hit_rate_at_k(pred_books, true_books, k))
        precisions.append(precision_at_k(pred_books, true_books, k))
        recalls.append(recall_at_k(pred_books, true_books, k))
        n_evaluated += 1

    if n_evaluated == 0:
        return {"hit_rate": 0.0, "precision": 0.0, "recall": 0.0, "n_users_evaluated": 0}

    return {
        "hit_rate":   float(np.mean(hit_rates)),
        "precision":  float(np.mean(precisions)),
        "recall":     float(np.mean(recalls)),
        "n_users_evaluated": n_evaluated,
    }


def evaluate_content_based_recommender(
    recommender,
    train_interactions: pd.DataFrame,
    test_interactions: pd.DataFrame,
    k: int = 10,
) -> dict:
    """
    Evaluate the content-based recommender on held-out users.

    Strategy
    --------
    For each test user:
      - Ground truth = books they interacted with in the test set.
      - Prediction   = top-k book recommendations from the CB model.

    Note: the CB model is fitted only on train interactions, so test books
    are genuinely held out.

    Parameters
    ----------
    recommender       : a fitted ContentBasedRecommender
    train_interactions: interactions used to fit the recommender
    test_interactions : held-out interactions
    k                 : cut-off rank

    Returns
    -------
    dict with keys: hit_rate, precision, recall, n_users_evaluated
    """
    test_users = test_interactions["user_id"].unique()

    hit_rates, precisions, recalls = [], [], []
    n_evaluated = 0

    for user_id in test_users:
        # Ground truth
        true_books = set(test_interactions[test_interactions["user_id"] == user_id]["book_id"].tolist())

        # We pass train_interactions so the model only sees training data
        recs = recommender.recommend(user_id, train_interactions, top_k=k)
        if recs.empty:
            continue

        pred_books = list(recs["book_id"])

        hit_rates.append(hit_rate_at_k(pred_books, true_books, k))
        precisions.append(precision_at_k(pred_books, true_books, k))
        recalls.append(recall_at_k(pred_books, true_books, k))
        n_evaluated += 1

    if n_evaluated == 0:
        return {"hit_rate": 0.0, "precision": 0.0, "recall": 0.0, "n_users_evaluated": 0}

    return {
        "hit_rate":   float(np.mean(hit_rates)),
        "precision":  float(np.mean(precisions)),
        "recall":     float(np.mean(recalls)),
        "n_users_evaluated": n_evaluated,
    }


def leave_one_book_out_split(
    interactions: pd.DataFrame,
    sample_users: int = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each user with ≥2 unique books, hold out one random book as the test item.
    Users with only 1 book are kept entirely in training.

    This is the preferred evaluation strategy for this dataset because:
      - It keeps users in both train and test, so sequential and content-based
        models have history to work from.
      - It mimics the real-world task: "given what the user has read, predict
        what they will read next."

    Parameters
    ----------
    interactions  : full interactions DataFrame
    sample_users  : if set, only evaluate on this many randomly sampled users
    random_state  : reproducibility seed

    Returns
    -------
    (train, test) DataFrames
    """
    rng = np.random.default_rng(random_state)
    all_users = interactions["user_id"].unique()

    if sample_users and sample_users < len(all_users):
        all_users = rng.choice(all_users, size=sample_users, replace=False)
        interactions = interactions[interactions["user_id"].isin(all_users)]

    train_rows, test_rows = [], []
    for uid, grp in interactions.groupby("user_id"):
        books = grp["book_id"].unique()
        if len(books) < 2:
            train_rows.append(grp)
            continue
        test_book = rng.choice(books, size=1)[0]
        test_rows.append(grp[grp["book_id"] == test_book])
        train_rows.append(grp[grp["book_id"] != test_book])

    train = pd.concat(train_rows, ignore_index=True)
    test = pd.concat(test_rows, ignore_index=True)
    return train, test


def format_results(results: dict, model_name: str) -> pd.DataFrame:
    """Format evaluation results as a clean summary DataFrame."""
    return pd.DataFrame([{
        "Model": model_name,
        "HitRate@K":  f"{results['hit_rate']:.4f}",
        "Precision@K": f"{results['precision']:.4f}",
        "Recall@K":   f"{results['recall']:.4f}",
        "Users Evaluated": results["n_users_evaluated"],
    }])
