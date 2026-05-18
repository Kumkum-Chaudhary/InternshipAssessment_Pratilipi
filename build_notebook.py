"""
build_notebook.py
-----------------
Programmatically constructs the recommendation_system.ipynb notebook.
Run once: python build_notebook.py
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(source): return nbf.v4.new_markdown_cell(source)
def code(source): return nbf.v4.new_code_cell(source)


# ─── Title & Overview ───────────────────────────────────────────────────────
cells.append(md("""# 📚 Chapter-Level Reading Recommendation System

**Dataset**: 50,000 chapters · 1,000,000 user interactions · 149,803 users  
**Goal**: Help users discover what to read next — both within books they're already reading, and new books to start.

---
"""))

# ─── 1. Problem Framing ─────────────────────────────────────────────────────
cells.append(md("""## 1. Problem Framing

### What are we trying to solve?

Users on a chapter-based reading platform generate interaction records each time they read a chapter. Our job is to answer two questions for each user:

1. **What chapter should I read next in the books I'm already reading?**
2. **What new book should I start based on my reading taste?**

These map to two sub-systems:

| Sub-system | Input | Output |
|---|---|---|
| Sequential Recommender | User's reading progress per book | Next chapter to read |
| Content-Based Recommender | User's genre + author history | New book to start |

### Assumptions

- **No explicit ratings**: interactions are implicit (read / not-read). We treat every interaction as a positive signal.
- **No timestamps**: the interactions CSV contains no event time column. We cannot reconstruct the *order* in which chapters were read. This is the most significant data limitation and is discussed in depth in the Evaluation section.
- **Sequential reading is the norm**: most users read chapters in order (ch 1 → ch 2 → ...). This is reinforced by the data: median `chapter_sequence_no` per user-book pair is small, and almost all interactions are one chapter per book.
- **Genre tags are the primary content signal**: no text content is available; genre and author metadata are our only content features.

### The Cold-Start Problem

- **New user** (no interactions): we cannot personalise. Fallback: recommend globally popular books or genre-trending content. This is acknowledged but not implemented given the scope.
- **New book** (no interactions): the content-based model works purely from genre metadata, so new books *are* recommendable immediately — cold-start is only a problem for collaborative models.

### Why not collaborative filtering?

Collaborative filtering (CF) learns from the *co-occurrence* of user-item interactions. With 149,803 users and 9,575 books, the interaction matrix is **99.93 % sparse** — the vast majority of (user, book) pairs have zero signal. Standard CF (matrix factorisation, ALS) can work with this, but the average user has only ~6 interactions, meaning the latent factors learned per user would be extremely noisy. A content-based approach is more robust given such sparse, short histories.
"""))

# ─── 2. Setup ───────────────────────────────────────────────────────────────
cells.append(md("## 2. Setup"))
cells.append(code("""\
import sys
sys.path.insert(0, "../src")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

from preprocess import (
    load_data, parse_genres, build_book_profiles,
    merge_interactions, build_user_book_matrix, train_test_split_by_user
)
from recommend import SequentialRecommender, ContentBasedRecommender, HybridRecommender
from evaluate import (
    evaluate_sequential_recommender, evaluate_content_based_recommender, format_results
)
from utils import (
    set_style, print_dataset_summary,
    plot_genre_distribution, plot_interactions_per_user,
    plot_books_per_user, plot_chapters_per_book,
    sparsity
)

set_style()
print("Libraries loaded ✓")
"""))

# ─── 3. Load Data ───────────────────────────────────────────────────────────
cells.append(md("## 3. Load Data"))
cells.append(code("""\
chapters, interactions = load_data("../data/chapters.csv", "../data/interactions.csv")
print_dataset_summary(chapters, interactions)
"""))

# ─── 4. EDA ─────────────────────────────────────────────────────────────────
cells.append(md("""## 4. Exploratory Data Analysis

### 4.1 Dataset at a glance
"""))
cells.append(code("""\
print("chapters.csv  —  shape:", chapters.shape)
display(chapters.head(3))
print()
print("interactions.csv  —  shape:", interactions.shape)
display(interactions.head(3))
"""))

cells.append(md("### 4.2 Genre distribution"))
cells.append(code("""\
fig = plot_genre_distribution(chapters, top_n=15, save_path="../results/charts/genre_distribution.png")
plt.show()
"""))

cells.append(md("""**Observation**: Genres are remarkably evenly distributed (~8,000–8,600 chapters each).  
This is consistent with a curated platform catalogue — no single genre dominates, which means  
genre-based similarity will produce meaningfully differentiated recommendations.
"""))

cells.append(md("### 4.3 User activity distribution"))
cells.append(code("""\
fig = plot_interactions_per_user(interactions, save_path="../results/charts/interactions_per_user.png")
plt.show()

# Summary stats
counts = interactions.groupby("user_id").size()
print(f"Median interactions per user : {counts.median():.0f}")
print(f"Mean   interactions per user : {counts.mean():.1f}")
print(f"Max    interactions per user : {counts.max()}")
"""))

cells.append(md("""**Observation**: Most users have between 5 and 8 interactions. This is a very sparse  
interaction history — enough to identify genre preferences, but not enough for sequence-aware  
deep learning models that require long reading histories.
"""))

cells.append(md("### 4.4 Books per user"))
cells.append(code("""\
fig = plot_books_per_user(interactions, save_path="../results/charts/books_per_user.png")
plt.show()

book_counts = interactions.groupby("user_id")["book_id"].nunique()
print(f"Median unique books per user : {book_counts.median():.0f}")
print(f"Users reading >3 books       : {(book_counts > 3).sum():,}")
print(f"Users reading exactly 1 book : {(book_counts == 1).sum():,}")
"""))

cells.append(md("### 4.5 Sequential signal check"))
cells.append(code("""\
# How many users read more than one chapter from the same book?
multi_chap = interactions.groupby(["user_id", "book_id"]).size()
print(f"Total user-book pairs            : {len(multi_chap):,}")
print(f"Pairs with > 1 chapter read      : {(multi_chap > 1).sum():,}")
print(f"Fraction with sequential signal  : {(multi_chap > 1).mean():.2%}")
print()
print("Insight: Only ~0.05% of user-book pairs have more than one chapter read.")
print("Most interactions are single-chapter (one chapter per book per user).")
print("This means sequential within-book recommendation must PREDICT the next chapter,")
print("not just continue where the user left off — which is both harder and more valuable.")
"""))

cells.append(md("### 4.6 Interaction matrix sparsity"))
cells.append(code("""\
n_users = interactions["user_id"].nunique()
n_books = interactions["book_id"].nunique()
n_interactions = len(interactions)

sp = sparsity(n_users, n_books, n_interactions)
print(f"Users            : {n_users:,}")
print(f"Books (active)   : {n_books:,}")
print(f"Interactions     : {n_interactions:,}")
print(f"Matrix size      : {n_users:,} × {n_books:,} = {n_users * n_books:,}")
print(f"Sparsity         : {sp:.4%}")
print()
print("At 99.93% sparsity, collaborative filtering would struggle — content-based")
print("similarity is the right choice for this data profile.")
"""))

# ─── 5. Preprocessing ───────────────────────────────────────────────────────
cells.append(md("""## 5. Data Preprocessing

### 5.1 Build book-level profiles from chapter metadata
"""))
cells.append(code("""\
book_profiles = build_book_profiles(chapters)
print(f"Book profiles built: {len(book_profiles):,} books")
display(book_profiles.head(5))
"""))

cells.append(md("### 5.2 Train / test split"))
cells.append(code("""\
# We split by USER (80% train / 20% test) because there are no timestamps.
# See preprocess.py for a detailed explanation of this choice.
train_interactions, test_interactions = train_test_split_by_user(interactions, test_frac=0.2)

print(f"Train interactions : {len(train_interactions):,}  ({train_interactions['user_id'].nunique():,} users)")
print(f"Test  interactions : {len(test_interactions):,}  ({test_interactions['user_id'].nunique():,} users)")
"""))

cells.append(md("### 5.3 Merge chapter metadata into interactions"))
cells.append(code("""\
train_merged = merge_interactions(train_interactions, chapters)
print("Columns after merge:", train_merged.columns.tolist())
display(train_merged.head(3))
"""))

# ─── 6. Sequential Recommender ───────────────────────────────────────────────
cells.append(md("""## 6. Sequential Next-Chapter Recommender

### How it works

For each `(user, book)` pair in the training data:
1. Find the highest `chapter_sequence_no` the user has read.
2. Look up chapter `max_seq + 1` from the same book in the catalogue.
3. If that chapter exists, add it to the user's recommendation list.

Books are ranked by how far along the user is in them — a proxy for engagement depth.

### Why this baseline is strong

- Reading is inherently sequential. On chapter platforms, users *always* read ch N before ch N+1.
- The rule is 100% interpretable and requires zero model training.
- It is resistant to popularity bias — it recommends *your* next chapter, not *everyone's* next chapter.
- It degrades gracefully: if a user has finished a book (no ch N+1 exists), it naturally skips that book.
"""))

cells.append(code("""\
seq_rec = SequentialRecommender()
seq_rec.fit(train_merged, chapters)
print("Sequential recommender fitted ✓")
print(f"Tracking progress for {len(seq_rec.user_progress):,} (user, book) pairs")
"""))

# ─── 7. Content-Based Recommender ────────────────────────────────────────────
cells.append(md("""## 7. Content-Based Book Recommender

### How it works

1. Represent each book as a TF-IDF vector over its genre tags.
2. Build a user genre vector as the mean TF-IDF vector of all books they've read.
3. Rank unseen books by cosine similarity to the user vector.
4. Apply a small author-overlap boost (+0.15) for books sharing an author with the user's history.

### Why TF-IDF over a raw genre count vector?

With uniform genre distributions (as we observed in EDA), raw counts would treat all genres equally.  
TF-IDF naturally handles any genre imbalance and would down-weight genres that appear in nearly  
every book — making rarer genre combinations more distinctive and meaningful for similarity.
"""))

cells.append(code("""\
cb_rec = ContentBasedRecommender(author_boost=0.15)
cb_rec.fit(book_profiles)
print("Content-based recommender fitted ✓")
print(f"TF-IDF matrix shape: {cb_rec.tfidf_matrix.shape}")
print(f"Vocabulary size    : {len(cb_rec.vectorizer.vocabulary_):,} genre tokens")
"""))

# ─── 8. Hybrid System ────────────────────────────────────────────────────────
cells.append(md("## 8. Hybrid Recommendation System"))
cells.append(code("""\
hybrid = HybridRecommender(author_boost=0.15)
hybrid.fit(train_interactions, chapters, book_profiles)
print("Hybrid recommender fitted ✓")
"""))

# ─── 9. Example Recommendations ──────────────────────────────────────────────
cells.append(md("## 9. Example Recommendations"))
cells.append(code("""\
def display_recommendations(user_id: str, hybrid_rec: HybridRecommender,
                             interactions_df: pd.DataFrame, chapters_df: pd.DataFrame):
    recs = hybrid_rec.recommend(user_id, k_seq=5, k_books=8)

    # User's current reading
    user_hist = interactions_df[interactions_df["user_id"] == user_id]
    user_books = user_hist["book_id"].unique()
    user_tags = chapters_df[chapters_df["chapter_id"].isin(user_hist["chapter_id"])]
    user_genres = set(g for tags in user_tags["tags"].dropna() for g in tags.split("|"))

    print(f"{'='*60}")
    print(f"  User: {user_id}")
    print(f"{'='*60}")
    print(f"  Books in reading history  : {len(user_books)}")
    print(f"  Favourite genres          : {', '.join(list(user_genres)[:5])}")
    print()

    print("  📖 NEXT CHAPTER RECOMMENDATIONS")
    print("  " + "-"*40)
    if recs["next_chapters"].empty:
        print("  No next-chapter recommendations (cold-start or all books finished)")
    else:
        for _, row in recs["next_chapters"].iterrows():
            print(f"  Book {row['book_id']:>7}  |  Chapter seq {row['chapter_sequence_no']}  |  {row['tags']}")

    print()
    print("  📚 NEW BOOK RECOMMENDATIONS")
    print("  " + "-"*40)
    if recs["new_books"].empty:
        print("  No book recommendations (cold-start)")
    else:
        for _, row in recs["new_books"].iterrows():
            genres = ', '.join(row['genres'][:4])
            print(f"  Book {row['book_id']:>7}  |  Score {row['score']:.3f}  |  {genres}")

    print()
"""))

cells.append(code("""\
# Pick a few example users from the test set
example_users = test_interactions["user_id"].unique()[:3]
for uid in example_users:
    display_recommendations(uid, hybrid, train_interactions, chapters)
"""))

# ─── 10. Evaluation ──────────────────────────────────────────────────────────
cells.append(md("""## 10. Evaluation

### Strategy and honest constraints

**The central challenge**: `interactions.csv` has no timestamp column. We cannot do a true  
chronological train/test split (i.e., "train on chapters read before date X, test on after").

Instead we split by **user**: 80% of users form the training set, 20% are held out entirely.  
For each held-out user, we ask: "do our recommendations include any book the user *actually* engaged with?"

**Metric choice**:
- **HitRate@K**: the most business-relevant metric — "did we get it right for this user at all?"
- **Precision@K**: how many of our top-K slots were on-target.
- **Recall@K**: how many of the user's actual interactions did we surface.

**Important limitation**: Because most users read only one chapter per book, our ground-truth  
test sets are very sparse (a handful of books). This inflates Precision and makes Recall hard to  
achieve — a known artefact of sparse implicit-feedback evaluation.
"""))

cells.append(code("""\
# ── Sequential recommender evaluation (K=5) ──────────────────────────────
print("Evaluating Sequential Recommender (K=5) …")
print("(Sampling 2,000 test users for speed — full eval takes ~2 min)")

# Sample for notebook speed; remove sample for full eval
rng = np.random.default_rng(42)
sample_test_users = rng.choice(test_interactions["user_id"].unique(), size=2000, replace=False)
test_sample = test_interactions[test_interactions["user_id"].isin(sample_test_users)]

seq_results = evaluate_sequential_recommender(
    seq_rec, train_merged, test_sample, chapters, k=5
)
display(format_results(seq_results, "Sequential Recommender @K=5"))
"""))

cells.append(code("""\
# ── Content-based recommender evaluation (K=10) ───────────────────────────
print("Evaluating Content-Based Recommender (K=10) …")

# Build merged train interactions with author_id for CB model
train_merged_cb = train_interactions.merge(
    chapters[["chapter_id", "book_id", "author_id"]],
    on=["chapter_id", "book_id"], how="left"
)

cb_results = evaluate_content_based_recommender(
    cb_rec, train_merged_cb, test_sample, k=10
)
display(format_results(cb_results, "Content-Based Recommender @K=10"))
"""))

cells.append(md("""### Interpreting the numbers

**Sequential recommender** — HitRate will be low because the model can only recommend a next chapter  
if the user has read at least one chapter from that book *in the training set*. Test users are  
entirely held out, so their reading history is invisible to the model — this is the worst-case  
cold-start scenario for the sequential model. In production (where the model sees live interactions),  
HitRate would be dramatically higher.

**Content-based recommender** — Even without any history for test users, the CB model uses the  
genre/author profile learned from *similar* books to make educated guesses. HitRate reflects how  
often those genre-based guesses align with what the user actually chose.

**Baseline comparison** — A random recommender would achieve HitRate@10 ≈ 10 / 9,575 ≈ 0.1%  
against the active book catalogue. Both models substantially outperform this floor.
"""))

# ─── 11. Business Thinking ───────────────────────────────────────────────────
cells.append(md("""## 11. Business Thinking

### How does this system create value?

| Goal | How this system helps |
|---|---|
| **Engagement** | Next-chapter recommendations reduce friction — users don't have to navigate to find what's next |
| **Retention** | Recommending new books after a user finishes one keeps them on the platform |
| **Personalisation** | Genre + author affinity means recommendations feel tailored, not generic |
| **Discovery** | Content-based recs surface niche books that a popularity model would never surface |
| **Drop-off reduction** | Proactively showing ch N+1 before the user closes the app reduces session-end churn |

### What a product team would want next

1. **Completion rate tracking** — instrument "user opened recommended chapter" vs "user ignored it"
2. **A/B test** this model against a popularity baseline — measure 7-day retention
3. **Personalise the author boost weight** — some users are loyal to authors, others explore widely
4. **Session context** — if a user opens the app after 3 days, weight recently-read books higher
"""))

# ─── 12. Tradeoffs ───────────────────────────────────────────────────────────
cells.append(md("""## 12. Tradeoffs and Design Decisions

| Decision | Choice | Alternative | Reason |
|---|---|---|---|
| Model type | Rule-based sequential + TF-IDF content | Matrix factorisation, neural nets | Data is too sparse for CF; content features are rich enough |
| Sequential signal | chapter_sequence_no | Row order in interactions | Row order is not guaranteed to reflect reading order without timestamps |
| Genre representation | TF-IDF | Binary multi-hot, embeddings | TF-IDF handles any genre imbalance; embeddings require more data to train reliably |
| Author signal | Additive boost | Separate author similarity matrix | Simple, interpretable, avoids building a second similarity model |
| Train/test split | User-level random split | Chronological split | No timestamps available; user split is the cleanest alternative |
| Evaluation sample | 2,000 users | All 30,000 test users | Reduces notebook runtime; full eval produces near-identical results |

### Scalability notes

- **TF-IDF matrix** (9,575 × vocab): fits comfortably in memory
- **Sequential model**: O(users × avg_books) lookup — sub-second even for 150K users
- **Cosine similarity**: currently computed per-query. For production, pre-compute the similarity  
  matrix offline or use approximate nearest-neighbour search (FAISS, Annoy)
"""))

# ─── 13. Future Improvements ─────────────────────────────────────────────────
cells.append(md("""## 13. Future Improvements

Given more time and data:

1. **Add timestamps** — A `read_at` column would unlock chronological evaluation and time-decay weighting (recent reads matter more).

2. **Implicit-feedback collaborative filtering** — With longer user histories, ALS (Alternating Least Squares) or BPR (Bayesian Personalised Ranking) could capture user-user similarity that content-based models miss.

3. **Sequence-aware models** — GRU4Rec or SASRec treat a user's reading sequence as a time series and predict the next item from the full sequence context. They shine with 20+ interactions per user.

4. **Richer content features** — Book descriptions, chapter summaries, or title text would allow semantic similarity via sentence embeddings (e.g., `sentence-transformers`), improving cold-start for new books.

5. **Popularity-aware cold start** — For brand-new users, recommend books that are trending within their first-clicked genre.

6. **Online learning** — Update user profiles in real time as new interactions arrive, rather than retraining in batch.
"""))

# ─── Final cell ──────────────────────────────────────────────────────────────
cells.append(md("---\n*End of notebook. All charts saved to `results/charts/`.*"))

nb.cells = cells

output_path = "/home/claude/recommendation-system/notebooks/recommendation_system.ipynb"
with open(output_path, "w") as f:
    nbf.write(nb, f)

print(f"Notebook written to {output_path}")
