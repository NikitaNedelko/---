from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


matplotlib.use("Agg")

import seaborn as sns
from matplotlib import pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "WineQT.csv"
PLOTS_DIR = BASE_DIR / "plots"

# Целевая переменная: итоговая оценка качества вина, которую прогнозирует модель.
TARGET_COLUMN = "quality"

# Служебный идентификатор записи. В обучении не используется, потому что не описывает свойства вина.
ID_COLUMN = "Id"

FEATURE_COLUMNS = [
    # Фиксированная кислотность: основная часть кислот, которые не испаряются при нагревании.
    "fixed acidity",
    # Летучая кислотность: количество летучих кислот, избыток которых может ухудшать вкус вина.
    "volatile acidity",
    # Лимонная кислота: показатель свежести и кислотного баланса вина.
    "citric acid",
    # Остаточный сахар: сахар, оставшийся после завершения брожения.
    "residual sugar",
    # Хлориды: содержание солей, влияющее на солоноватость вкуса.
    "chlorides",
    # Свободный диоксид серы: часть SO2, доступная для защиты вина от окисления и микробов.
    "free sulfur dioxide",
    # Общий диоксид серы: суммарное количество свободного и связанного SO2.
    "total sulfur dioxide",
    # Плотность: показатель, связанный с содержанием сахара и алкоголя.
    "density",
    # pH: уровень кислотности вина.
    "pH",
    # Сульфаты: соединения серы, влияющие на стабильность и вкус вина.
    "sulphates",
    # Алкоголь: процентное содержание спирта в вине.
    "alcohol",
]

PAIRPLOT_COLUMNS = [
    # Целевая переменная для сравнения с наиболее важными признаками.
    "quality",
    # Один из признаков с высокой корреляцией с качеством вина.
    "alcohol",
    # Признак, заметно связанный с ухудшением/изменением качества.
    "volatile acidity",
    # Признак, связанный со стабильностью и вкусом вина.
    "sulphates",
    # Признак, отражающий кислотный баланс вина.
    "citric acid",
]


def load_data() -> pd.DataFrame:
    """Загружает локальный датасет Wine Quality."""
    return pd.read_csv(DATASET_PATH)


def print_primary_analysis(data: pd.DataFrame) -> None:
    print("Первые строки датасета:")
    print(data.head())

    print("\nРазмер датасета:")
    print(f"Строк: {data.shape[0]}, столбцов: {data.shape[1]}")

    print("\nИнформация о столбцах:")
    data.info()

    print("\nКоличество пропущенных значений:")
    print(data.isna().sum())

    print("\nСтатистическое описание:")
    print(data.describe())


def validate_columns(data: pd.DataFrame) -> None:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"В датасете отсутствуют обязательные столбцы: {missing_columns}")


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    validate_columns(data)

    if ID_COLUMN in data.columns:
        print(f"\nИсключен служебный столбец: {ID_COLUMN}")

    model_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    prepared_data = data[model_columns].dropna().copy()

    if len(prepared_data) != len(data):
        removed_rows = len(data) - len(prepared_data)
        print(f"\nУдалено строк с пропущенными значениями: {removed_rows}")

    X = prepared_data[FEATURE_COLUMNS]
    y = prepared_data[TARGET_COLUMN]
    return prepared_data, X, y


def save_distributions(data: pd.DataFrame) -> None:
    columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    axes = data[columns].hist(bins=20, figsize=(16, 12))

    for ax in axes.ravel():
        ax.set_xlabel(ax.get_title())
        ax.set_ylabel("Частота")

    plt.suptitle("Распределения признаков Wine Quality", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "distributions.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_pairplot(data: pd.DataFrame) -> None:
    pairplot_data = data[PAIRPLOT_COLUMNS]
    grid = sns.pairplot(pairplot_data, diag_kind="hist", corner=True)
    grid.fig.suptitle("Парные зависимости признаков Wine Quality", y=1.02)
    grid.fig.savefig(PLOTS_DIR / "pairplot.png", dpi=150, bbox_inches="tight")
    plt.close(grid.fig)


def save_correlation_heatmap(data: pd.DataFrame) -> pd.Series:
    columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr_matrix = data[columns].corr(numeric_only=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Тепловая карта корреляций Wine Quality")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    return (
        corr_matrix[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .abs()
        .sort_values(ascending=False)
    )


def save_data_visualizations(data: pd.DataFrame) -> pd.Series:
    PLOTS_DIR.mkdir(exist_ok=True)
    save_distributions(data)
    save_pairplot(data)
    return save_correlation_heatmap(data)


def train_linear_regression(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[LinearRegression, pd.DataFrame, pd.Series, np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return model, X_test, y_test, y_pred


def print_metrics(y_test: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        "R^2": r2,
    }

    print("\nМетрики качества модели:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    return metrics


def save_prediction_plot(y_test: pd.Series, y_pred: np.ndarray) -> None:
    min_value = min(y_test.min(), y_pred.min())
    max_value = max(y_test.max(), y_pred.max())

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.7)
    plt.plot([min_value, max_value], [min_value, max_value], color="red", linestyle="--")
    plt.xlabel("Истинное качество вина")
    plt.ylabel("Предсказанное качество вина")
    plt.title("Сравнение истинных и предсказанных значений")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_residuals_plot(y_test: pd.Series, y_pred: np.ndarray) -> None:
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, kde=True)
    plt.xlabel("Ошибка прогноза")
    plt.ylabel("Частота")
    plt.title("Распределение ошибок линейной регрессии")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_prediction_visualizations(y_test: pd.Series, y_pred: np.ndarray) -> None:
    save_prediction_plot(y_test, y_pred)
    save_residuals_plot(y_test, y_pred)


def print_model_summary(
    top_correlations: pd.Series,
    metrics: dict[str, float],
) -> None:
    print("\nНаиболее связанные с quality признаки по модулю корреляции:")
    print(top_correlations.head(5))

    print("\nИспользованные признаки:")
    print(", ".join(FEATURE_COLUMNS))

    print("\nВывод:")
    print(
        "Линейная регрессия позволяет получить базовый прогноз качества вина "
        "по физико-химическим характеристикам. Так как quality является "
        "дискретной оценкой, предсказания модели являются вещественными "
        "значениями, поэтому качество модели нужно оценивать по RMSE, MAE и R^2."
    )
    print(
        f"При текущем разделении данных модель получила R^2={metrics['R^2']:.4f}; "
        "для более точного решения можно сравнить ее с другими моделями."
    )


def main() -> None:
    sns.set_theme(style="whitegrid")

    data = load_data()
    print_primary_analysis(data)

    prepared_data, X, y = prepare_data(data)
    top_correlations = save_data_visualizations(prepared_data)

    _, X_test, y_test, y_pred = train_linear_regression(X, y)
    print(f"\nРазмер тестовой выборки: {len(X_test)} строк")

    metrics = print_metrics(y_test, y_pred)
    save_prediction_visualizations(y_test, y_pred)
    print_model_summary(top_correlations, metrics)

    print(f"\nГрафики сохранены в папку: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
