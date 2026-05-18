"""
preprocess.py
-------------
Data loading and preprocessing for the reading recommendation system.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer


def load_data(chapters_path: str, interactions_path: str):
    """Load chapters and interactions CSVs and return raw DataFrames."""
    chapters = pd.read_csv(chapters_path)
    interactions = pd.read_csv(interactions_path)
    return chapters, interactions


def parse_genres(tags_series: pd.Series) -> pd.Series:
    """Split pipe-separated genre tags into lists."""
    return tags_series.fillna("").apply(lambda x: x.split("|") if x else [])


def build_book_profiles(chapters: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate chapter-level metadata to the book level.

    For each book, collect:
      - all unique genres  (union across chapters)
      - all unique author_ids
      - earliest published_date
    """
    book_profiles = (
        chapters.groupby("book_id")
        .agg(
            genres=("tags", lambda x: list({g for tags in x for g in tags.split("|") if g})),
            authors=("author_id", lambda x: list(x.unique())),
            earliest_date=("published_date", "min"),
            chapter_count=("chapter_id", "count"),
        )
        .reset_index()
    )
    return book_profiles


def merge_interactions(interactions: pd.DataFrame, chapters: pd.DataFrame) -> pd.DataFrame:
    """
    Join interactions with chapter metadata (sequence number, tags, author).
    All interactions are guaranteed to match chapters (verified in EDA).
    """
    merged = interactions.merge(
        chapters[["chapter_id", "chapter_sequence_no", "book_id", "tags", "author_id"]],
        on=["chapter_id", "book_id"],
        how="left",
    )
    return merged


def build_user_book_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    """
    Build a user × book implicit-feedback matrix.
    Value = number of chapters a user has read in that book.
    """
    matrix = (
        interactions.groupby(["user_id", "book_id"])
        .size()
        .reset_index(name="chapters_read")
    )
    return matrix


def get_user_genre_profile(user_id: str, interactions: pd.DataFrame, chapters: pd.DataFrame) -> dict:
    """
    Return a genre-frequency dict for a given user based on their reading history.
    Useful for content-based filtering.
    """
    user_chapters = interactions[interactions["user_id"] == user_id]["chapter_id"]
    user_meta = chapters[chapters["chapter_id"].isin(user_chapters)]

    genre_counts: dict = {}
    for tags in user_meta["tags"].dropna():
        for genre in tags.split("|"):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
    return genre_counts


def train_test_split_by_user(
    interactions: pd.DataFrame, test_frac: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split users randomly into train/test sets.

    Because the interactions table has no timestamp column, we cannot do a
    true chronological split at the row level.  Instead we hold out a random
    20 % of *users* entirely for evaluation — their interactions form the
    test set, the remainder form the train set.

    This is a standard evaluation strategy for recommendation systems when
    timestamp data is unavailable (cf. Koren 2009; Rendle et al. 2009).
    """
    rng = np.random.default_rng(random_state)
    all_users = interactions["user_id"].unique()
    n_test = int(len(all_users) * test_frac)
    test_users = set(rng.choice(all_users, size=n_test, replace=False))

    train = interactions[~interactions["user_id"].isin(test_users)].copy()
    test = interactions[interactions["user_id"].isin(test_users)].copy()
    return train, test
