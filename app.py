"""
app.py
------
Lightweight Streamlit demo for the reading recommendation system.

Run with:
    streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocess import load_data, build_book_profiles, merge_interactions
from recommend import HybridRecommender
from utils import set_style, genre_counts

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reading Recommender",
    page_icon="📚",
    layout="wide",
)

# ── Load and cache data ───────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_everything():
    DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
    chapters, interactions = load_data(
        os.path.join(DATA_DIR, "chapters.csv"),
        os.path.join(DATA_DIR, "interactions.csv"),
    )
    book_profiles = build_book_profiles(chapters)
    return chapters, interactions, book_profiles


@st.cache_resource(show_spinner="Training recommender…")
def train_model(interactions, chapters, book_profiles):
    hybrid = HybridRecommender(author_boost=0.15)
    hybrid.fit(interactions, chapters, book_profiles)
    return hybrid


chapters, interactions, book_profiles = load_everything()
hybrid = train_model(interactions, chapters, book_profiles)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📚 Reading Recommender")
st.sidebar.markdown("---")

all_users = sorted(interactions["user_id"].unique())
user_id = st.sidebar.selectbox("Select a User ID", all_users, index=0)
k_books = st.sidebar.slider("New book recommendations", min_value=3, max_value=15, value=8)
k_chapters = st.sidebar.slider("Next-chapter recommendations", min_value=1, max_value=10, value=5)

st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.markdown(
    "Hybrid system combining a sequential next-chapter rule-based model "
    "with a TF-IDF content-based book recommender."
)

# ── Main area ────────────────────────────────────────────────────────────────
st.title(f"Recommendations for `{user_id}`")

# User reading history
user_hist = interactions[interactions["user_id"] == user_id]
user_chapters = chapters[chapters["chapter_id"].isin(user_hist["chapter_id"])]
user_genres_list = [g for tags in user_chapters["tags"].dropna() for g in tags.split("|")]
user_genre_counts = pd.Series(user_genres_list).value_counts()

col1, col2, col3 = st.columns(3)
col1.metric("Books read", user_hist["book_id"].nunique())
col2.metric("Chapters read", len(user_hist))
col3.metric("Top genre", user_genre_counts.index[0] if len(user_genre_counts) else "—")

st.markdown("---")

# Get recommendations
recs = hybrid.recommend(user_id, k_seq=k_chapters, k_books=k_books)

left, right = st.columns(2)

with left:
    st.subheader("📖 Next Chapter to Read")
    if recs["next_chapters"].empty:
        st.info(
            "No next-chapter recommendations available. "
            "This user may have finished all their books, or is new to the platform."
        )
    else:
        for _, row in recs["next_chapters"].iterrows():
            with st.container():
                st.markdown(
                    f"**Book {row['book_id']}** — Chapter {int(row['chapter_sequence_no'])}"
                )
                st.caption(f"Genres: {row['tags']}")
                st.progress(
                    min(int(row["current_seq"]) / 20, 1.0),
                    text=f"Progress: chapter {int(row['current_seq'])} read"
                )

with right:
    st.subheader("📚 New Books to Start")
    if recs["new_books"].empty:
        st.info("No book recommendations (user not found in training data).")
    else:
        for _, row in recs["new_books"].iterrows():
            with st.container():
                genres_str = ", ".join(row["genres"][:4])
                author_badge = " 🖊️ *author match*" if row["author_overlap"] else ""
                st.markdown(f"**Book {row['book_id']}**{author_badge}")
                st.caption(f"Genres: {genres_str}  |  Score: {row['score']:.3f}")

st.markdown("---")

# User genre profile chart
st.subheader("🎭 User Genre Profile")
if len(user_genre_counts) > 0:
    set_style()
    fig, ax = plt.subplots(figsize=(8, 3))
    top_genres = user_genre_counts.head(8)
    ax.barh(top_genres.index[::-1], top_genres.values[::-1], color="#4C72B0", alpha=0.85)
    ax.set_xlabel("Chapters read")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)
else:
    st.info("No genre data available for this user.")
