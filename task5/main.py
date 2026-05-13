from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


matplotlib.use("Agg")

import seaborn as sns
from matplotlib import pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "WineQT.csv"
PLOTS_DIR = BASE_DIR / "plots"

TARGET_COLUMN = "quality"
ID_COLUMN = "Id"

FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

K_RANGE = range(2, 11)
RANDOM_STATE = 42
MAX_ITER = 300
N_INIT = 10


def load_data() -> pd.DataFrame:
    """Загружает локальный датасет Wine Quality."""
    return pd.read_csv(DATASET_PATH)


def print_primary_analysis(data: pd.DataFrame) -> None:
    print("Первые строки датасета:")
    print(data.head())

    print("\nРазмер датасета:")
    print(f"Строк: {data.shape[0]}, столбцов: {data.shape[1]}")

    print("\nТипы столбцов:")
    print(data.dtypes)

    print("\nКоличество пропущенных значений:")
    print(data.isna().sum())

    print("\nРаспределение quality:")
    print(data[TARGET_COLUMN].value_counts().sort_index())


def validate_columns(data: pd.DataFrame) -> None:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"В датасете отсутствуют обязательные столбцы: {missing_columns}")


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    validate_columns(data)

    print(f"\nИсключен служебный столбец: {ID_COLUMN}")
    print(
        f"Столбец {TARGET_COLUMN} не используется как признак k-means, "
        "но сохраняется для анализа кластеров."
    )

    model_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    prepared_data = data[model_columns].dropna().copy()

    removed_rows = len(data) - len(prepared_data)
    if removed_rows:
        print(f"\nУдалено строк с пропущенными значениями: {removed_rows}")
    else:
        print("\nПропущенных значений в используемых столбцах нет.")

    X = prepared_data[FEATURE_COLUMNS]
    y = prepared_data[TARGET_COLUMN]
    return prepared_data, X, y


def scale_features(X: pd.DataFrame) -> tuple[StandardScaler, np.ndarray]:
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(X)
    return scaler, scaled_features


def build_kmeans(n_clusters: int) -> KMeans:
    return KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        max_iter=MAX_ITER,
        n_init=N_INIT,
    )


def evaluate_cluster_counts(scaled_features: np.ndarray) -> pd.DataFrame:
    results = []

    for k in K_RANGE:
        kmeans = build_kmeans(k)
        labels = kmeans.fit_predict(scaled_features)
        results.append(
            {
                "clusters": k,
                "inertia": kmeans.inertia_,
                "silhouette": silhouette_score(scaled_features, labels),
            }
        )

    return pd.DataFrame(results)


def choose_cluster_count(cluster_scores: pd.DataFrame) -> int:
    best_row = cluster_scores.sort_values(
        by=["silhouette", "clusters"],
        ascending=[False, True],
    ).iloc[0]
    return int(best_row["clusters"])


def save_elbow_plot(cluster_scores: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=cluster_scores, x="clusters", y="inertia", marker="o")
    plt.title("Метод локтя для выбора числа кластеров")
    plt.xlabel("Количество кластеров")
    plt.ylabel("Внутрикластерное расстояние")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "elbow_method.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_silhouette_plot(cluster_scores: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=cluster_scores, x="clusters", y="silhouette", marker="o")
    plt.title("Силуэтный коэффициент для разных k")
    plt.xlabel("Количество кластеров")
    plt.ylabel("Silhouette score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "silhouette_scores.png", dpi=150, bbox_inches="tight")
    plt.close()


def calculate_between_cluster_distance(centers: np.ndarray) -> float:
    total_distance = 0.0

    for first_index in range(len(centers)):
        for second_index in range(first_index + 1, len(centers)):
            difference = centers[first_index] - centers[second_index]
            total_distance += float(np.sum(difference**2))

    return total_distance


def print_cluster_metrics(
    kmeans: KMeans,
    scaled_features: np.ndarray,
    labels: np.ndarray,
    quality: pd.Series,
) -> dict[str, float]:
    metrics = {
        "inertia": kmeans.inertia_,
        "between_cluster_distance": calculate_between_cluster_distance(
            kmeans.cluster_centers_
        ),
        "silhouette": silhouette_score(scaled_features, labels),
        "davies_bouldin": davies_bouldin_score(scaled_features, labels),
        "calinski_harabasz": calinski_harabasz_score(scaled_features, labels),
        "adjusted_rand": adjusted_rand_score(quality, labels),
    }

    print("\nМетрики качества кластеризации:")
    print(f"Внутрикластерное расстояние: {metrics['inertia']:.4f}")
    print(
        "Межкластерное расстояние между центроидами: "
        f"{metrics['between_cluster_distance']:.4f}"
    )
    print(f"Силуэтный коэффициент: {metrics['silhouette']:.4f}")
    print(f"Davies-Bouldin score: {metrics['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz score: {metrics['calinski_harabasz']:.4f}")
    print(f"Adjusted Rand Index по quality: {metrics['adjusted_rand']:.4f}")

    return metrics


def save_cluster_pca_plot(scaled_features: np.ndarray, labels: np.ndarray, kmeans: KMeans) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    transformed_features = pca.fit_transform(scaled_features)
    transformed_centers = pca.transform(kmeans.cluster_centers_)

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        x=transformed_features[:, 0],
        y=transformed_features[:, 1],
        hue=labels,
        palette="tab10",
        alpha=0.75,
        edgecolor=None,
    )
    plt.scatter(
        transformed_centers[:, 0],
        transformed_centers[:, 1],
        marker="X",
        s=220,
        c="black",
        label="Центроиды",
    )
    plt.title("Кластеры k-means в пространстве PCA")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(title="Кластер")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "clusters_pca.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_quality_pca_plot(scaled_features: np.ndarray, quality: pd.Series) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    transformed_features = pca.fit_transform(scaled_features)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        transformed_features[:, 0],
        transformed_features[:, 1],
        c=quality,
        cmap="viridis",
        alpha=0.75,
    )
    plt.colorbar(scatter, label="quality")
    plt.title("Оценки quality в пространстве PCA")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "quality_pca.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_visualizations(
    cluster_scores: pd.DataFrame,
    scaled_features: np.ndarray,
    labels: np.ndarray,
    kmeans: KMeans,
    quality: pd.Series,
) -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    save_elbow_plot(cluster_scores)
    save_silhouette_plot(cluster_scores)
    save_cluster_pca_plot(scaled_features, labels, kmeans)
    save_quality_pca_plot(scaled_features, quality)


def print_cluster_analysis(
    prepared_data: pd.DataFrame,
    scaled_features: np.ndarray,
    labels: np.ndarray,
) -> None:
    analysis_data = prepared_data.copy()
    analysis_data["cluster"] = labels

    scaled_data = pd.DataFrame(scaled_features, columns=FEATURE_COLUMNS)
    scaled_data["cluster"] = labels

    print("\nКоличество объектов в кластерах:")
    print(analysis_data["cluster"].value_counts().sort_index())

    print("\nСредние значения признаков по кластерам:")
    print(analysis_data.groupby("cluster")[FEATURE_COLUMNS].mean().round(3))

    print("\nРаспределение quality по кластерам:")
    print(pd.crosstab(analysis_data["cluster"], analysis_data[TARGET_COLUMN]))

    feature_ranges = (
        scaled_data.groupby("cluster")[FEATURE_COLUMNS]
        .mean()
        .agg(lambda values: values.max() - values.min())
        .sort_values(ascending=False)
    )

    print("\nПризнаки с наибольшим вкладом в различие кластеров:")
    print(feature_ranges.head(5).round(3))


def print_summary(selected_clusters: int, metrics: dict[str, float]) -> None:
    print("\nВывод:")
    print(
        f"Для датасета WineQT итоговое количество кластеров: {selected_clusters}. "
        "Перед обучением признаки были стандартизированы, потому что k-means "
        "использует расстояния между объектами."
    )
    print(
        "Столбец quality не участвовал в обучении и использовался только для "
        "сравнения найденных групп с экспертной оценкой качества вина."
    )
    print(
        f"Силуэтный коэффициент равен {metrics['silhouette']:.4f}; "
        "это показывает умеренное разделение объектов, что ожидаемо для "
        "винного датасета с близкими физико-химическими характеристиками."
    )
    print(
        "Самые различающиеся признаки по средним значениям кластеров стоит "
        "использовать в отчете как основные факторы формирования групп."
    )
    print(f"\nГрафики сохранены в папку: {PLOTS_DIR}")


def main() -> None:
    sns.set_theme(style="whitegrid")

    data = load_data()
    print_primary_analysis(data)

    prepared_data, X, quality = prepare_data(data)
    _, scaled_features = scale_features(X)

    cluster_scores = evaluate_cluster_counts(scaled_features)
    print("\nОценка числа кластеров:")
    print(cluster_scores.round(4))

    selected_clusters = choose_cluster_count(cluster_scores)
    print(f"\nВыбранное количество кластеров: {selected_clusters}")

    kmeans = build_kmeans(selected_clusters)
    labels = kmeans.fit_predict(scaled_features)

    metrics = print_cluster_metrics(kmeans, scaled_features, labels, quality)
    save_visualizations(cluster_scores, scaled_features, labels, kmeans, quality)
    print_cluster_analysis(prepared_data, scaled_features, labels)
    print_summary(selected_clusters, metrics)


if __name__ == "__main__":
    main()
