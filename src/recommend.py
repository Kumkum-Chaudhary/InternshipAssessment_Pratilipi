"""
recommend.py
------------
Sequential next-chapter recommender and content-based book recommender.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sequential Recommender  (next-chapter within a book)
# ─────────────────────────────────────────────────────────────────────────────

class SequentialRecommender:
    """
    Recommends the next chapter a user should read within each book they
    have started.

    Logic
    -----
    For every (user, book) pair in the training interactions:
      1. Find the highest chapter_sequence_no the user has read.
      2. Look up the chapter whose sequence_no = max + 1 in the same book.
      3. If that chapter exists in our catalogue, recommend it.

    This is a *deterministic* rule-based model — simple, interpretable,
    and surprisingly strong as a baseline because sequential reading is
    the dominant behaviour on chapter-based platforms.
    """

    def __init__(self):
        self.chapters_df = None          # full chapters catalogue
        self.user_progress = None        # DataFrame: user_id, book_id, max_seq

    def fit(self, interactions: pd.DataFrame, chapters: pd.DataFrame):
        """
        Learn user reading progress from interactions.

        Parameters
        ----------
        interactions : DataFrame with columns [user_id, chapter_id, book_id]
                       already merged with chapter_sequence_no
        chapters     : full chapters catalogue
        """
        self.chapters_df = chapters.copy()

        # For each (user, book) pair find the furthest chapter read
        self.user_progress = (
            interactions
            .groupby(["user_id", "book_id"])["chapter_sequence_no"]
            .max()
            .reset_index()
            .rename(columns={"chapter_sequence_no": "max_seq"})
        )
        return self

    def recommend(self, user_id: str, top_k: int = 5) -> pd.DataFrame:
        """
        Return up to top_k next-chapter recommendations for a user.

        Each row in the result is a candidate next chapter, ordered by the
        book in which the user is furthest along (as a proxy for engagement).

        Returns an empty DataFrame if the user is unknown (cold-start).
        """
        if self.user_progress is None:
            raise RuntimeError("Call fit() before recommend().")

        user_books = self.user_progress[self.user_progress["user_id"] == user_id]
        if user_books.empty:
            return pd.DataFrame()   # cold-start — handled by caller

        candidates = []
        for _, row in user_books.iterrows():
            next_seq = row["max_seq"] + 1
            next_chapter = self.chapters_df[
                (self.chapters_df["book_id"] == row["book_id"]) &
                (self.chapters_df["chapter_sequence_no"] == next_seq)
            ]
            if not next_chapter.empty:
                rec = next_chapter.iloc[0].to_dict()
                rec["current_seq"] = row["max_seq"]
                candidates.append(rec)

        if not candidates:
            return pd.DataFrame()

        result = pd.DataFrame(candidates)
        # Sort: prefer books where user is furthest along → higher engagement signal
        result = result.sort_values("current_seq", ascending=False).head(top_k)
        return result.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Content-Based Book Recommender  (genre + author similarity)
# ─────────────────────────────────────────────────────────────────────────────

class ContentBasedRecommender:
    """
    Recommends new books based on cosine similarity of TF-IDF genre vectors.

    Why TF-IDF on genres?
    ----------------------
    Each book is described by a bag of genre tags.  Rare genres (e.g.
    "Paranormal") carry more signal than common ones (e.g. "Fiction"), so
    TF-IDF naturally down-weights genres that appear in almost every book —
    a behaviour we want for meaningful similarity scores.

    Author signal is added as a lightweight boost: if a candidate book
    shares an author with any book the user has read, its score is bumped
    by `author_boost`.
    """

    def __init__(self, author_boost: float = 0.15):
        self.author_boost = author_boost
        self.book_profiles = None
        self.tfidf_matrix = None
        self.book_ids = None
        self.vectorizer = TfidfVectorizer(tokenizer=lambda x: x, lowercase=False)

    def fit(self, book_profiles: pd.DataFrame):
        """
        Build a TF-IDF matrix over book genre tags.

        Parameters
        ----------
        book_profiles : DataFrame with columns [book_id, genres, authors]
                        where genres is a list of strings.
        """
        self.book_profiles = book_profiles.reset_index(drop=True)
        self.book_ids = self.book_profiles["book_id"].tolist()

        genre_lists = self.book_profiles["genres"].tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(genre_lists)
        return self

    def _user_genre_vector(self, user_books: list[int]) -> np.ndarray:
        """
        Build a mean TF-IDF vector representing the user's genre taste.
        Average the vectors of all books the user has interacted with.
        """
        indices = [
            self.book_ids.index(bid)
            for bid in user_books
            if bid in self.book_ids
        ]
        if not indices:
            return None
        user_matrix = self.tfidf_matrix[indices]
        return np.asarray(user_matrix.mean(axis=0))

    def recommend(
        self,
        user_id: str,
        interactions: pd.DataFrame,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """
        Return top_k book recommendations for a user.

        Excludes books the user has already interacted with.
        Applies an author-overlap boost on top of cosine similarity.

        Returns an empty DataFrame for cold-start users.
        """
        if self.book_profiles is None:
            raise RuntimeError("Call fit() before recommend().")

        # Books this user has already read
        user_rows = interactions[interactions["user_id"] == user_id]
        if user_rows.empty:
            return pd.DataFrame()

        read_books = set(user_rows["book_id"].unique())
        user_authors = set(user_rows["author_id"].unique()) if "author_id" in user_rows.columns else set()

        # Build user genre vector
        user_vec = self._user_genre_vector(list(read_books))
        if user_vec is None:
            return pd.DataFrame()

        # Cosine similarity against all books in catalogue
        sims = cosine_similarity(user_vec, self.tfidf_matrix).flatten()

        results = self.book_profiles.copy()
        results["similarity"] = sims

        # Author boost
        results["author_overlap"] = results["authors"].apply(
            lambda authors: bool(set(authors) & user_authors)
        )
        results["score"] = results["similarity"] + results["author_overlap"] * self.author_boost

        # Remove already-read books
        results = results[~results["book_id"].isin(read_books)]

        # Sort and return top_k
        results = results.sort_values("score", ascending=False).head(top_k)
        return results[["book_id", "genres", "authors", "similarity", "author_overlap", "score"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Hybrid Recommender  (combines both signals)
# ─────────────────────────────────────────────────────────────────────────────

class HybridRecommender:
    """
    Thin wrapper that returns both next-chapter and new-book recommendations
    in a single call.

    This is the entry point used by the Streamlit app and the notebook.
    """

    def __init__(self, author_boost: float = 0.15):
        self.seq_rec = SequentialRecommender()
        self.cb_rec = ContentBasedRecommender(author_boost=author_boost)

    def fit(
        self,
        interactions: pd.DataFrame,
        chapters: pd.DataFrame,
        book_profiles: pd.DataFrame,
    ):
        merged = interactions.merge(
            chapters[["chapter_id", "book_id", "chapter_sequence_no", "author_id"]],
            on=["chapter_id", "book_id"],
            how="left",
        )
        self.merged_interactions = merged  # keep for CB look-ups
        self.seq_rec.fit(merged, chapters)
        self.cb_rec.fit(book_profiles)
        return self

    def recommend(self, user_id: str, k_seq: int = 5, k_books: int = 10) -> dict:
        """
        Returns
        -------
        dict with keys:
          'next_chapters' — DataFrame from SequentialRecommender
          'new_books'     — DataFrame from ContentBasedRecommender
        """
        next_chapters = self.seq_rec.recommend(user_id, top_k=k_seq)
        new_books = self.cb_rec.recommend(user_id, self.merged_interactions, top_k=k_books)
        return {"next_chapters": next_chapters, "new_books": new_books}
