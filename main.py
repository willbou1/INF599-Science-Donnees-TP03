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

    # Trooop de données alors on va prendre 10%
    users = train_ratings["userId"].drop_duplicates().sample(
        frac=0.02, random_state=42
    )
    train_ratings = train_ratings[
        train_ratings["userId"].isin(users)
    ]
    evaluation_ratings = evaluation_ratings[
        evaluation_ratings["userId"].isin(users)
    ]   

    # Matrice utilisateurs x films
    R = train_ratings.pivot(index="userId", columns="movieId", values="rating")

    # Corrélation de Pearson entre utilisateurs
    similarities = R.T.corr(min_periods=3)

    def predict(user, movie):
        if user not in R.index or movie not in R.columns:
            return train_ratings["rating"].mean()

        neighbors = similarities[user].drop(index=user)
        neighbors = neighbors[neighbors > 0].nlargest(20)

        ratings = R[movie].dropna()
        neighbors = neighbors[neighbors.index.isin(ratings.index)]

        if neighbors.empty:
            return R.loc[user].mean()

        return np.clip(
            (neighbors * ratings[neighbors.index]).sum() / neighbors.sum(),
            1, 5
        )

    evaluation_ratings["prediction"] = [
        predict(row.userId, row.movieId)
        for row in evaluation_ratings.itertuples()
    ]

    print("Scores: ")
    print(evaluation_ratings["rating"])
    print("Scores prédits: ")
    print(evaluation_ratings["prediction"])

    mae = (
        evaluation_ratings["rating"] - evaluation_ratings["prediction"]
    ).abs().mean()
    print(f"MAE : {mae:.4f}")

