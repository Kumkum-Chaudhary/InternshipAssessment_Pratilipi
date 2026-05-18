"""
utils.py
--------
Shared helper utilities.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from collections import Counter


# ── Plotting style ────────────────────────────────────────────────────────────

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]


def set_style():
    """Apply a clean, consistent matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "axes.spines.top":  False,
        "axes.spines.right": False,
        "axes.grid":        True,
        "grid.color":       "#EEEEEE",
        "grid.linewidth":   0.8,
        "font.size":        12,
        "axes.titlesize":   14,
        "axes.labelsize":   12,
    })


# ── EDA helpers ───────────────────────────────────────────────────────────────

def genre_counts(chapters: pd.DataFrame) -> pd.Series:
    """Count total occurrences of each genre across all chapters."""
    all_genres = []
    for tags in chapters["tags"].dropna():
        all_genres.extend(tags.split("|"))
    return pd.Series(Counter(all_genres)).sort_values(ascending=False)


def plot_genre_distribution(chapters: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """Bar chart of the top-N genres by frequency."""
    set_style()
    counts = genre_counts(chapters).head(top_n)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(counts.index, counts.values, color=PALETTE[0], alpha=0.85)
    ax.set_title(f"Top {top_n} Genres by Chapter Count")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Chapter Count")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_interactions_per_user(interactions: pd.DataFrame, save_path: str = None):
    """Histogram of interactions per user."""
    set_style()
    counts = interactions.groupby("user_id").size()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=30, color=PALETTE[1], edgecolor="white", alpha=0.85)
    ax.set_title("Distribution of Interactions per User")
    ax.set_xlabel("Number of Interactions")
    ax.set_ylabel("Number of Users")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_books_per_user(interactions: pd.DataFrame, save_path: str = None):
    """Histogram of unique books per user."""
    set_style()
    counts = interactions.groupby("user_id")["book_id"].nunique()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=20, color=PALETTE[2], edgecolor="white", alpha=0.85)
    ax.set_title("Distribution of Unique Books per User")
    ax.set_xlabel("Number of Unique Books")
    ax.set_ylabel("Number of Users")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_chapters_per_book(chapters: pd.DataFrame, save_path: str = None):
    """Histogram of chapters per book."""
    set_style()
    counts = chapters.groupby("book_id")["chapter_id"].count()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=20, color=PALETTE[3], edgecolor="white", alpha=0.85)
    ax.set_title("Distribution of Chapters per Book")
    ax.set_xlabel("Number of Chapters")
    ax.set_ylabel("Number of Books")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def sparsity(n_users: int, n_books: int, n_interactions: int) -> float:
    """Compute the sparsity of the user-book interaction matrix."""
    return 1 - (n_interactions / (n_users * n_books))


def print_dataset_summary(chapters: pd.DataFrame, interactions: pd.DataFrame):
    """Print a concise dataset summary."""
    n_users = interactions["user_id"].nunique()
    n_books = interactions["book_id"].nunique()
    n_interactions = len(interactions)
    sp = sparsity(n_users, n_books, n_interactions)

    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"Chapters (catalogue)  : {len(chapters):>10,}")
    print(f"Unique books in data  : {chapters['book_id'].nunique():>10,}")
    print(f"Interactions          : {n_interactions:>10,}")
    print(f"Unique users          : {n_users:>10,}")
    print(f"Unique books (active) : {n_books:>10,}")
    print(f"Avg interactions/user : {n_interactions/n_users:>10.1f}")
    print(f"Avg chapters/book     : {len(chapters)/chapters['book_id'].nunique():>10.1f}")
    print(f"Interaction matrix    ")
    print(f"  sparsity            : {sp:>10.4%}")
    print("=" * 50)
