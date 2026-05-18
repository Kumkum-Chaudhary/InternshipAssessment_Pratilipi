# 📚 Chapter-Level Reading Recommendation System

A hybrid recommendation system for a chapter-based reading platform, combining a **sequential next-chapter recommender** with a **content-based book recommender**.

---

## Project Overview

Users on the platform generate one interaction record per chapter they read. This system answers two questions for every user:

1. **What chapter should I read next** in the books I'm already reading?
2. **What new book should I start** based on my reading history?

The approach is deliberately practical: no deep learning, no external data, and every decision is explainable.

---

## Methodology

### Sequential Recommender
- For each `(user, book)` pair, find the highest `chapter_sequence_no` the user has read.
- Recommend `chapter_sequence_no + 1` from the same book.
- Rank books by reading depth (how far the user has progressed) as a proxy for engagement.
- **O(1) lookup per user** — no training cost.

### Content-Based Recommender
- Represent each book as a **TF-IDF vector** of its genre tags.
- Build a user vector as the **mean of TF-IDF vectors** for all books they've read.
- Rank unseen books by **cosine similarity** to the user vector.
- Apply a small **author-overlap boost** (+0.15) for books sharing an author with the user's history.

### Hybrid System
Both sub-systems are wrapped in `HybridRecommender`, which returns next-chapter and new-book recommendations in a single call.

---

## Dataset

| File | Rows | Description |
|---|---|---|
| `chapters.csv` | 50,000 | Chapter metadata: `chapter_id`, `book_id`, `chapter_sequence_no`, `author_id`, `published_date`, `tags` |
| `interactions.csv` | 1,000,000 | User–chapter interactions: `user_id`, `chapter_id`, `book_id` |

Key statistics:
- 149,803 unique users
- 9,575 unique active books
- Interaction matrix sparsity: **99.93%**
- Median interactions per user: **6**
- 15 genre categories, evenly distributed

---

## Project Structure

```
recommendation-system/
├── data/
│   ├── chapters.csv
│   └── interactions.csv
├── notebooks/
│   └── recommendation_system.ipynb   ← main analysis
├── src/
│   ├── preprocess.py                 ← data loading & splitting
│   ├── recommend.py                  ← model implementations
│   ├── evaluate.py                   ← metrics (HitRate, Precision, Recall)
│   └── utils.py                      ← plotting helpers
├── results/
│   ├── charts/                       ← saved visualisations
│   └── outputs/
├── app.py                            ← Streamlit demo
├── build_notebook.py                 ← notebook generator (dev only)
├── requirements.txt
└── README.md
```

---

## Setup & Running

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the notebook
```bash
jupyter notebook notebooks/recommendation_system.ipynb
```

### 3. Run the Streamlit demo
```bash
streamlit run app.py
```

---

## Evaluation Strategy

Because `interactions.csv` has **no timestamp column**, a chronological split is not possible.  
We instead hold out a random 20% of users entirely.

**Metrics at cut-off K**:

| Metric | Definition | Why it matters |
|---|---|---|
| HitRate@K | ≥1 recommendation was relevant | "Did we help this user at all?" |
| Precision@K | Fraction of top-K that were relevant | Quality of the ranked list |
| Recall@K | Fraction of relevant items surfaced | Coverage of user's actual interests |

**Known limitation**: With only ~6 interactions per user and a single held-out interaction per (user, book) pair in the test set, Recall is structurally low — this is a property of sparse evaluation sets, not model failure.

---

## Sample Output

```
══════════════════════════════════════════════════════════════
  User: user_2378720
══════════════════════════════════════════════════════════════
  Books in reading history  : 6
  Favourite genres          : Crime, Historical Fiction, Thriller

  📖 NEXT CHAPTER RECOMMENDATIONS
  ────────────────────────────────────────
  Book  444295  |  Chapter seq 4  |  Crime|Thriller
  Book  785684  |  Chapter seq 3  |  Historical Fiction
  ...

  📚 NEW BOOK RECOMMENDATIONS
  ────────────────────────────────────────
  Book  103847  |  Score 0.821  |  Crime, Thriller, Mystery
  Book   29104  |  Score 0.789  |  Historical Fiction, Literary Fiction
  ...
```

---

## Limitations

- **No timestamps**: unable to model reading recency or do chronological evaluation.
- **Single chapter per book**: 99.95% of user–book pairs have exactly one chapter read — very thin sequential signal.
- **No text content**: recommendations rely entirely on genre tags and author identity.
- **Cold start**: new users receive no personalised recommendations (not implemented within scope).

---

## Future Improvements

1. **Timestamps** — Enable chronological evaluation and time-decay weighting.
2. **Implicit-feedback CF** — ALS or BPR when longer user histories become available.
3. **Sequence-aware models** — GRU4Rec or SASRec for users with 20+ interactions.
4. **Semantic embeddings** — Sentence transformers on book descriptions for richer content similarity.
5. **Popularity fallback** — Genre-trending books for cold-start users.
6. **Online updates** — Real-time profile updates as users read new chapters.

---

## Tech Stack

- Python 3.10+
- pandas · numpy · scikit-learn · matplotlib · streamlit
