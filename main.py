import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.sparse import csr_matrix
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split

Path("output").mkdir(parents=True, exist_ok=True)
args = set(sys.argv[1:])

if args & {"pt1", "pt2"}:
    movies = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")


if "pt1" in args:
    print("==================== Partie 1 ====================")
    genre_counts = (
        movies["genres"]
        .str.split("|")
        .explode()
        .loc[lambda x: x != "(no genres listed)"]
        .value_counts()
    )

    print("Nombre de films par catégorie :")
    print(genre_counts)

    plt.figure(figsize=(12, 6))
    genre_counts.plot(kind="bar")
    plt.title("Nombre de films par genre")
    plt.xlabel("Genre")
    plt.ylabel("Nombre de films")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("output/partie_1.png", dpi=300, bbox_inches="tight")
    plt.show()

if "pt2" in args:
    print("\n==================== Partie 2 ====================")
    valid_movies = movies[movies["genres"] != "(no genres listed)"]
    valid_movie_ids = valid_movies["movieId"]

    valid_ratings = ratings[ratings["movieId"].isin(valid_movie_ids)].copy()
    rating_mapping = {
        5.5: 5,
        4.5: 4,
        3.5: 3,
        2.5: 2,
        1.5: 1,
        0.5: 1
    }
    valid_ratings["rating"] = valid_ratings["rating"].replace(rating_mapping)

    valid_movies.to_csv("output/movies1.csv", index=False)
    print("Génération de output/movies1.csv")
    valid_ratings.to_csv("output/ratings1.csv", index=False)
    print("Génération de output/ratings1.csv")

if args & {"pt3", "pt4"}:
    valid_movies = pd.read_csv("output/movies1.csv")
    valid_ratings = pd.read_csv("output/ratings1.csv")

    print("\n==================== Partie 3 ====================")
    content_matrix = valid_movies["genres"].str.get_dummies(sep="|")
    content_matrix.index = valid_movies["movieId"]

    print("Matrice binaire de contenu :")
    print(content_matrix)

    print("\n==================== Partie 4 ====================")
    train_data = valid_ratings.merge(
        content_matrix,
        left_on="movieId",
        right_index=True
    )

    profile_matrix = train_data.drop(
        columns=["userId", "movieId", "rating", "timestamp"]
    ).multiply(train_data["rating"], axis=0)
    profile_matrix["userId"] = train_data["userId"]
    profile_matrix = profile_matrix.groupby("userId").sum()

    print("Matrice de profil des utilisateurs :")
    print(profile_matrix)

if "pt5" in args:
    print("\n==================== Partie 5 ====================")
    valid_ratings = pd.read_csv("output/ratings1.csv")

    train_ratings, evaluation_ratings = train_test_split(
        valid_ratings,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    print(f"Nombre de ratings d'apprentissage : {len(train_ratings)}")
    print(f"Nombre de ratings d'évaluation : {len(evaluation_ratings)}")

    train_ratings.to_csv("output/ratings_apprentissage.csv", index=False)
    print("Génération de output/ratings_apprentissage.csv")
    evaluation_ratings.to_csv("output/ratings_evaluation.csv", index=False)
    print("Génération de output/ratings_evaluation.csv")

if "pt6" in args:
    print("\n==================== Partie 6 ====================")
    train_ratings = pd.read_csv("output/ratings_apprentissage.csv")
    evaluation_ratings = pd.read_csv("output/ratings_evaluation.csv")

    # Convert IDs into compact integer indices
    users = pd.Index(train_ratings["userId"].unique())
    movies = pd.Index(train_ratings["movieId"].unique())

    user_idx = users.get_indexer(train_ratings["userId"])
    movie_idx = movies.get_indexer(train_ratings["movieId"])

    # Sparse user x movie matrix
    R = csr_matrix(
        (train_ratings["rating"].to_numpy(), (user_idx, movie_idx)),
        shape=(len(users), len(movies))
    )

    # User averages
    user_means = np.asarray(R.sum(axis=1)).ravel() / np.maximum(
        np.diff(R.indptr), 1
    )

    global_mean = train_ratings["rating"].mean()

    # Users who rated each movie
    movie_users = defaultdict(set)

    for u, m in zip(user_idx, movie_idx):
        movie_users[m].add(u)

    # Cache Pearson similarities
    similarity_cache = {}

    def similarity(u, v):
        key = (min(u, v), max(u, v))

        if key in similarity_cache:
            return similarity_cache[key]

        start_u, end_u = R.indptr[u], R.indptr[u + 1]
        start_v, end_v = R.indptr[v], R.indptr[v + 1]

        movies_u = R.indices[start_u:end_u]
        ratings_u = R.data[start_u:end_u]

        movies_v = R.indices[start_v:end_v]
        ratings_v = R.data[start_v:end_v]

        common, idx_u, idx_v = np.intersect1d(
            movies_u, movies_v, return_indices=True
        )

        if len(common) < 3:
            similarity_cache[key] = 0.0
            return 0.0

        a = ratings_u[idx_u] - user_means[u]
        b = ratings_v[idx_v] - user_means[v]

        denominator = np.linalg.norm(a) * np.linalg.norm(b)

        sim = np.dot(a, b) / denominator if denominator else 0.0

        similarity_cache[key] = sim
        return sim


    def predict(user, movie):
        if user not in users or movie not in movies:
            return global_mean

        u = users.get_loc(user)
        m = movies.get_loc(movie)

        candidates = movie_users[m]

        neighbors = []

        for v in candidates:
            if v == u:
                continue

            sim = similarity(u, v)

            if sim > 0:
                neighbors.append((sim, v))

        neighbors = sorted(
            neighbors, reverse=True
        )[:20]

        if not neighbors:
            return user_means[u]

        numerator = 0.0
        denominator = 0.0

        for sim, v in neighbors:
            start, end = R.indptr[v], R.indptr[v + 1]
            pos = np.searchsorted(R.indices[start:end], m)

            if pos < end - start and R.indices[start + pos] == m:
                rating = R.data[start + pos]
                numerator += sim * rating
                denominator += sim

        if denominator == 0:
            return user_means[u]

        return np.clip(numerator / denominator, 1, 5)


    evaluation_ratings["prediction"] = [
        predict(row.userId, row.movieId)
        for row in evaluation_ratings.itertuples()
    ]

    mae = np.abs(
        evaluation_ratings["rating"] -
        evaluation_ratings["prediction"]
    ).mean()

    print(f"MAE : {mae:.4f}")

