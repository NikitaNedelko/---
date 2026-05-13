from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

DATASET_SLUG = "nalisha/job-salary-prediction-dataset"
DATASET_FILENAME = "job_salary_prediction_dataset.csv"

NUMERIC_COLUMNS = [
    "experience_years",
    "skills_count",
    "certifications",
    "salary",
]
CATEGORICAL_COLUMNS = [
    "job_title",
    "education_level",
    "industry",
    "company_size",
    "location",
    "remote_work",
]
GROUP_BY_COLUMNS = [
    "education_level",
    "industry",
    "company_size",
    "remote_work",
    "location",
    "job_title",
]
ALL_COLUMNS = [
    "job_title",
    "experience_years",
    "education_level",
    "skills_count",
    "industry",
    "company_size",
    "location",
    "remote_work",
    "certifications",
    "salary",
]
EXPECTED_RANGES = {
    "experience_years": (0, 20),
    "skills_count": (1, 19),
    "certifications": (0, 5),
    "salary": (31867, 333046),
}
TASK_DIR = Path(__file__).resolve().parent
PLOTS_DIR = TASK_DIR / "plots"
RUSSIAN_LABELS = {
    "job_title": "Должность",
    "experience_years": "Опыт работы, лет",
    "education_level": "Уровень образования",
    "skills_count": "Количество навыков",
    "industry": "Отрасль",
    "company_size": "Размер компании",
    "location": "Локация",
    "remote_work": "Удалённый формат работы",
    "certifications": "Количество сертификатов",
    "salary": "Зарплата",
    "metric": "Показатель",
    "column": "Поле",
    "mean": "Среднее",
    "median": "Медиана",
    "mode": "Мода",
    "std": "Стандартное отклонение",
    "min": "Минимум",
    "max": "Максимум",
    "unique_values": "Уникальных значений",
    "missing_count": "Пропусков",
    "feature": "Признак",
    "corr_with_salary": "Корреляция с зарплатой",
    "count": "Количество",
    "mean_salary": "Средняя зарплата",
    "sum_salary": "Суммарная зарплата",
    "experience_bucket": "Группа стажа",
}
VALUE_LABELS = {
    "remote_work": {
        "Yes": "Да",
        "No": "Нет",
        "Hybrid": "Гибридный формат",
    },
    "education_level": {
        "High School": "Среднее образование",
        "Diploma": "Диплом",
        "Bachelor": "Бакалавр",
        "Master": "Магистр",
        "PhD": "PhD",
    },
    "company_size": {
        "Startup": "Стартап",
        "Small": "Малая",
        "Medium": "Средняя",
        "Large": "Крупная",
        "Enterprise": "Корпорация",
    },
}
PLOT_DESCRIPTIONS = [
    {
        "file": "histograms.png",
        "name": "Распределения числовых признаков",
        "description": (
            "Для дискретных признаков показаны столбчатые диаграммы точных значений, а для зарплаты - гистограмма с линиями среднего и медианы. "
            "Такой формат делает распределения читаемыми и позволяет видеть, какие значения встречаются чаще."
        ),
    },
    {
        "file": "boxplots.png",
        "name": "Ящики с усами для зарплаты по группам",
        "description": (
            "Каждая панель показывает распределение зарплаты внутри конкретных групп: по образованию, размеру компании, формату работы и стажу. "
            "Линия внутри коробки - медиана, сама коробка - центральные 50% значений, усы - типичный разброс, точки за пределами - выбросы."
        ),
    },
    {
        "file": "categorical_counts.png",
        "name": "Столбчатые диаграммы средней зарплаты по категориям",
        "description": (
            "Показывают, как меняется средняя зарплата в зависимости от категориального признака. "
            "Такой формат полезнее обычного подсчёта частот, потому что позволяет сразу видеть различия между группами."
        ),
    },
    {
        "file": "correlation_heatmap.png",
        "name": "Тепловая карта корреляций",
        "description": (
            "Показывает силу линейной связи между числовыми признаками. "
            "Чем ближе коэффициент к 1 или -1, тем сильнее связь; значения около 0 означают слабую зависимость."
        ),
    },
    {
        "file": "scatter_plots.png",
        "name": "Точечные диаграммы связи признаков с зарплатой",
        "description": (
            "Каждая точка соответствует одной записи датасета. "
            "Графики помогают увидеть общий тренд и плотность наблюдений между опытом, навыками, сертификатами и зарплатой."
        ),
    },
    {
        "file": "pairplot_numeric.png",
        "name": "Агрегированные зависимости зарплаты от числовых признаков",
        "description": (
            "График показывает, как меняется средняя зарплата при изменении стажа, количества навыков и сертификатов, а также как устроена совместная зависимость зарплаты от стажа и навыков. "
            "Это более читаемый агрегированный вид вместо шумной матрицы попарных точек."
        ),
    },
]


def label_for(column: str) -> str:
    return RUSSIAN_LABELS.get(column, column)


def localize_value(column: str, value: Any) -> Any:
    if column in {"column", "feature", "metric"} and isinstance(value, str):
        return label_for(value)
    if isinstance(value, str):
        value_map = VALUE_LABELS.get(column, {})
        return value_map.get(value, value)
    return value


def print_title(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def format_number(value: float) -> str:
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def format_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    display_columns = [label_for(column) for column in columns]
    widths = {}
    for column, display_column in zip(columns, display_columns):
        widths[column] = len(display_column)
        for row in rows:
            widths[column] = max(
                widths[column], len(str(localize_value(column, row[column])))
            )

    header = " | ".join(
        str(display_column).ljust(widths[column])
        for column, display_column in zip(columns, display_columns)
    )
    separator = "-+-".join("-" * widths[column] for column in columns)
    body = [
        " | ".join(
            str(localize_value(column, row[column])).ljust(widths[column])
            for column in columns
        )
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def try_download_dataset_dir() -> Path | None:
    try:
        import kagglehub  # type: ignore
    except ModuleNotFoundError:
        return None

    try:
        dataset_dir = kagglehub.dataset_download(DATASET_SLUG)
    except Exception as error:  # pragma: no cover - defensive fallback
        print(f"Не удалось скачать датасет через kagglehub: {error}")
        return None
    return Path(dataset_dir)


def find_cached_dataset_csv() -> Path:
    dataset_dir = try_download_dataset_dir()
    if dataset_dir is not None:
        csv_files = sorted(dataset_dir.glob("*.csv"))
        if csv_files:
            return csv_files[0]

    candidate_paths = [
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "nalisha"
        / "job-salary-prediction-dataset"
        / "versions"
        / "1"
        / DATASET_FILENAME,
        TASK_DIR / DATASET_FILENAME,
    ]

    windows_users_dir = Path("/mnt/c/Users")
    if windows_users_dir.exists():
        for user_dir in windows_users_dir.iterdir():
            candidate_paths.append(
                user_dir
                / ".cache"
                / "kagglehub"
                / "datasets"
                / "nalisha"
                / "job-salary-prediction-dataset"
                / "versions"
                / "1"
                / DATASET_FILENAME
            )

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "CSV-файл датасета не найден. Установите kagglehub или положите "
        f"{DATASET_FILENAME} рядом с main.py."
    )


def parse_row(raw_row: dict[str, str]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for column in NUMERIC_COLUMNS:
        row[column] = int(raw_row[column])
    for column in CATEGORICAL_COLUMNS:
        row[column] = raw_row[column].strip()
    return row


def load_dataset(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [parse_row(row) for row in reader]


def dataset_shape(rows: list[dict[str, Any]]) -> tuple[int, int]:
    return len(rows), len(ALL_COLUMNS)


def count_missing_values(rows: list[dict[str, Any]]) -> dict[str, int]:
    missing = {column: 0 for column in ALL_COLUMNS}
    for row in rows:
        for column, value in row.items():
            if isinstance(value, str):
                if value.strip() == "":
                    missing[column] += 1
            elif value is None:
                missing[column] += 1
    return missing


def count_duplicates(rows: list[dict[str, Any]]) -> int:
    seen: set[tuple[Any, ...]] = set()
    duplicates = 0
    for row in rows:
        signature = tuple(row[column] for column in ALL_COLUMNS)
        if signature in seen:
            duplicates += 1
        else:
            seen.add(signature)
    return duplicates


def validate_numeric_ranges(rows: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for column, (expected_min, expected_max) in EXPECTED_RANGES.items():
        values = [row[column] for row in rows]
        actual_min = min(values)
        actual_max = max(values)
        if actual_min < expected_min or actual_max > expected_max:
            issues.append(
                f"{column}: фактический диапазон {actual_min}..{actual_max}, "
                f"ожидался {expected_min}..{expected_max}"
            )
    return issues


def summarize_numeric(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary_rows = []
    for column in NUMERIC_COLUMNS:
        values = [row[column] for row in rows]
        modes = statistics.multimode(values)
        summary_rows.append(
            {
                "column": column,
                "mean": format_number(statistics.mean(values)),
                "median": format_number(statistics.median(values)),
                "mode": format_number(modes[0]),
                "std": format_number(statistics.pstdev(values)),
                "min": format_number(min(values)),
                "max": format_number(max(values)),
            }
        )
    return summary_rows


def summarize_categorical(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary_rows = []
    for column in CATEGORICAL_COLUMNS:
        unique_values = {row[column] for row in rows}
        summary_rows.append({"column": column, "unique_values": len(unique_values)})
    return summary_rows


def get_head_rows(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    return [{column: row[column] for column in ALL_COLUMNS} for row in rows[:limit]]


def pearson_correlation(xs: list[int], ys: list[int]) -> float:
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denominator_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if denominator_x == 0 or denominator_y == 0:
        return 0.0
    return numerator / (denominator_x * denominator_y)


def correlation_matrix(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matrix_rows = []
    series = {column: [row[column] for row in rows] for column in NUMERIC_COLUMNS}
    for source in NUMERIC_COLUMNS:
        row = {"metric": source}
        for target in NUMERIC_COLUMNS:
            row[target] = f"{pearson_correlation(series[source], series[target]):.4f}"
        matrix_rows.append(row)
    return matrix_rows


def strongest_salary_correlations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    salary_values = [row["salary"] for row in rows]
    results = []
    for column in NUMERIC_COLUMNS:
        if column == "salary":
            continue
        values = [row[column] for row in rows]
        results.append(
            {
                "feature": column,
                "corr_with_salary": f"{pearson_correlation(values, salary_values):.4f}",
            }
        )
    return sorted(
        results, key=lambda item: abs(float(item["corr_with_salary"])), reverse=True
    )


def group_salary_statistics(
    rows: list[dict[str, Any]], group_column: str
) -> list[dict[str, Any]]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_column])].append(row["salary"])

    result_rows = []
    for group_name, salaries in grouped.items():
        result_rows.append(
            {
                group_column: group_name,
                "count": len(salaries),
                "mean_salary": format_number(statistics.mean(salaries)),
                "sum_salary": format_number(sum(salaries)),
            }
        )

    return sorted(
        result_rows, key=lambda item: float(item["mean_salary"]), reverse=True
    )


def experience_bucket(value: int) -> str:
    if value <= 2:
        return "0-2"
    if value <= 5:
        return "3-5"
    if value <= 10:
        return "6-10"
    if value <= 15:
        return "11-15"
    return "16-20"


def salary_by_experience_bucket(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[experience_bucket(row["experience_years"])].append(row["salary"])

    ordered_buckets = ["0-2", "3-5", "6-10", "11-15", "16-20"]
    result_rows = []
    for bucket in ordered_buckets:
        salaries = grouped[bucket]
        result_rows.append(
            {
                "experience_bucket": bucket,
                "count": len(salaries),
                "mean_salary": format_number(statistics.mean(salaries)),
            }
        )
    return result_rows


def combined_group_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for row in rows:
        key = (row["education_level"], row["remote_work"])
        grouped[key].append(row["salary"])

    result_rows = []
    for (education_level, remote_work), salaries in grouped.items():
        result_rows.append(
            {
                "education_level": education_level,
                "remote_work": remote_work,
                "count": len(salaries),
                "mean_salary": format_number(statistics.mean(salaries)),
            }
        )
    return sorted(
        result_rows, key=lambda item: float(item["mean_salary"]), reverse=True
    )


def mean_salary_by_numeric_value(
    rows: list[dict[str, Any]], column: str
) -> list[dict[str, Any]]:
    grouped: defaultdict[int, list[int]] = defaultdict(list)
    for row in rows:
        grouped[row[column]].append(row["salary"])

    result_rows = []
    for value in sorted(grouped):
        salaries = grouped[value]
        result_rows.append(
            {
                "value": value,
                "count": len(salaries),
                "mean_salary": statistics.mean(salaries),
            }
        )
    return result_rows


def salary_distribution_by_group(
    rows: list[dict[str, Any]], column: str
) -> tuple[list[str], list[list[int]]]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[str(row[column])].append(row["salary"])

    ordered_keys = sorted(grouped, key=lambda key: statistics.mean(grouped[key]))
    labels = [str(localize_value(column, key)) for key in ordered_keys]
    values = [grouped[key] for key in ordered_keys]
    return labels, values


def salary_distribution_by_experience_bucket(
    rows: list[dict[str, Any]],
) -> tuple[list[str], list[list[int]]]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[experience_bucket(row["experience_years"])].append(row["salary"])

    ordered_keys = ["0-2", "3-5", "6-10", "11-15", "16-20"]
    labels = ordered_keys
    values = [grouped[key] for key in ordered_keys]
    return labels, values


def print_dataset_overview(rows: list[dict[str, Any]], csv_path: Path) -> None:
    row_count, column_count = dataset_shape(rows)

    print_title("Путь к датасету")
    print(csv_path)

    print_title("Размер и структура")
    print(f"Строк: {row_count}")
    print(f"Столбцов: {column_count}")
    print("Валюта зарплаты: в исходном датасете явно не указана.")
    print("Числовые поля:", ", ".join(label_for(column) for column in NUMERIC_COLUMNS))
    print(
        "Категориальные поля:",
        ", ".join(label_for(column) for column in CATEGORICAL_COLUMNS),
    )

    print_title("Первые строки")
    head_rows = get_head_rows(rows)
    print(
        format_table(
            head_rows,
            ALL_COLUMNS,
        )
    )


def print_quality_report(rows: list[dict[str, Any]]) -> None:
    print_title("Проверка качества данных")

    missing_values = count_missing_values(rows)
    missing_rows = [
        {"column": column, "missing_count": count}
        for column, count in missing_values.items()
    ]
    print(format_table(missing_rows, ["column", "missing_count"]))
    print(f"\nПолных дубликатов: {count_duplicates(rows)}")

    range_issues = validate_numeric_ranges(rows)
    if range_issues:
        print("\nОбнаружены проблемы с диапазонами:")
        for issue in range_issues:
            print(f"- {issue}")
    else:
        print("\nДиапазоны числовых полей совпадают с ожидаемыми.")


def print_numeric_report(rows: list[dict[str, Any]]) -> None:
    print_title("Описательная статистика")
    stats_rows = summarize_numeric(rows)
    print(
        format_table(
            stats_rows,
            ["column", "mean", "median", "mode", "std", "min", "max"],
        )
    )


def print_categorical_report(rows: list[dict[str, Any]]) -> None:
    print_title("Уникальные значения категориальных признаков")
    unique_rows = summarize_categorical(rows)
    print(format_table(unique_rows, ["column", "unique_values"]))


def print_correlation_report(rows: list[dict[str, Any]]) -> None:
    print_title("Корреляционная матрица")
    corr_rows = correlation_matrix(rows)
    print(format_table(corr_rows, ["metric", *NUMERIC_COLUMNS]))

    print_title("Связь числовых признаков с зарплатой")
    strongest_rows = strongest_salary_correlations(rows)
    print(format_table(strongest_rows, ["feature", "corr_with_salary"]))


def print_grouping_report(rows: list[dict[str, Any]]) -> None:
    print_title("Средняя зарплата по группам стажа")
    bucket_rows = salary_by_experience_bucket(rows)
    print(format_table(bucket_rows, ["experience_bucket", "count", "mean_salary"]))

    for group_column in GROUP_BY_COLUMNS:
        print_title(f"Группировка по признаку «{label_for(group_column)}»")
        group_rows = group_salary_statistics(rows, group_column)
        print(
            format_table(
                group_rows[:10],
                [group_column, "count", "mean_salary", "sum_salary"],
            )
        )

    print_title(
        "Комбинированная группировка: "
        f"{label_for('education_level')} + {label_for('remote_work')}"
    )
    combo_rows = combined_group_statistics(rows)
    print(
        format_table(
            combo_rows[:10],
            ["education_level", "remote_work", "count", "mean_salary"],
        )
    )


def print_interpretation(rows: list[dict[str, Any]]) -> None:
    salary_corr = strongest_salary_correlations(rows)
    top_feature = salary_corr[0]
    weakest_feature = salary_corr[-1]
    top_education = group_salary_statistics(rows, "education_level")[0]
    top_company_size = group_salary_statistics(rows, "company_size")[0]
    top_location = group_salary_statistics(rows, "location")[0]

    print_title("Краткая интерпретация")
    print(
        f"Самая сильная числовая связь с зарплатой у признака "
        f"{label_for(top_feature['feature'])} ({top_feature['corr_with_salary']})."
    )
    print(
        f"Самая слабая связь среди числовых факторов у признака "
        f"{label_for(weakest_feature['feature'])} ({weakest_feature['corr_with_salary']})."
    )
    print(
        f"Самая высокая средняя зарплата по образованию у группы "
        f"{localize_value('education_level', top_education['education_level'])}: "
        f"{top_education['mean_salary']}."
    )
    print(
        f"Самая высокая средняя зарплата по размеру компании у группы "
        f"{localize_value('company_size', top_company_size['company_size'])}: "
        f"{top_company_size['mean_salary']}."
    )
    print(
        f"Самая высокая средняя зарплата по локации у группы "
        f"{top_location['location']}: {top_location['mean_salary']}."
    )
    print(
        "Временной компонент в датасете отсутствует, поэтому временные ряды не строятся."
    )


def print_console_summary() -> None:
    print_title("Что программа выводит в консоль")
    print(
        "1. Путь к CSV-файлу и общую структуру датасета: количество строк, столбцов и первые записи."
    )
    print(
        "2. Проверку качества данных: число пропусков, число дубликатов и контроль диапазонов числовых полей."
    )
    print(
        "3. Описательную статистику по числовым признакам и количество уникальных значений по категориальным."
    )
    print("4. Корреляционную матрицу и таблицу связи числовых признаков с зарплатой.")
    print(
        "5. Группировки по основным категориальным признакам и интерпретацию результатов."
    )
    print(
        "6. Сообщение о графиках: либо пути к сохранённым изображениям, либо честное уведомление, что matplotlib не установлен."
    )
    print(
        "7. Пояснение по валюте: программа отдельно сообщает, что валюта поля salary в датасете явно не подписана."
    )


def print_plot_descriptions() -> None:
    print_title("Описание графиков")
    for item in PLOT_DESCRIPTIONS:
        print(f"{item['name']} ({item['file']})")
        print(item["description"])
        print()


def sample_rows(rows: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    if len(rows) <= size:
        return rows
    random.seed(42)
    return random.sample(rows, size)


def save_plots(rows: list[dict[str, Any]]) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print_title("Визуализация")
        print(
            "matplotlib не установлен. Текстовый анализ выполнен, "
            "но графики не построены."
        )
        return []

    plt.style.use("bmh")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10

    PLOTS_DIR.mkdir(exist_ok=True)
    saved_paths: list[Path] = []

    def save_current_figure(filename: str) -> None:
        output_path = PLOTS_DIR / filename
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        saved_paths.append(output_path)

    numeric_data = {column: [row[column] for row in rows] for column in NUMERIC_COLUMNS}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    discrete_columns = [
        ("experience_years", "#2a9d8f"),
        ("skills_count", "#457b9d"),
        ("certifications", "#f4a261"),
    ]
    for axis, (column, color) in zip(axes.flat[:3], discrete_columns):
        stats_rows = mean_salary_by_numeric_value(rows, column)
        x_values = [item["value"] for item in stats_rows]
        counts = [item["count"] for item in stats_rows]
        axis.bar(x_values, counts, color=color, edgecolor="white", width=0.85)
        axis.set_title(f"Распределение: {label_for(column)}")
        axis.set_xlabel(label_for(column))
        axis.set_ylabel("Количество записей")
        axis.set_xticks(x_values)

    salary_axis = axes.flat[3]
    salary_values = numeric_data["salary"]
    salary_axis.hist(salary_values, bins=30, color="#8d5a97", edgecolor="white")
    salary_axis.axvline(
        statistics.mean(salary_values),
        color="#d62828",
        linestyle="--",
        linewidth=1.8,
        label="Среднее",
    )
    salary_axis.axvline(
        statistics.median(salary_values),
        color="#264653",
        linestyle=":",
        linewidth=1.8,
        label="Медиана",
    )
    salary_axis.set_title("Распределение: Зарплата")
    salary_axis.set_xlabel("Зарплата")
    salary_axis.set_ylabel("Количество записей")
    salary_axis.legend(loc="upper right", fontsize=8)
    save_current_figure("histograms.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    box_panels = [
        ("education_level", "#7bdff2", "Зарплата по уровню образования"),
        ("company_size", "#b2f7ef", "Зарплата по размеру компании"),
        ("remote_work", "#eff7f6", "Зарплата по формату работы"),
        ("experience_bucket", "#f7d6e0", "Зарплата по группам стажа"),
    ]
    for axis, (column, color, title) in zip(axes.flat, box_panels):
        if column == "experience_bucket":
            labels, values = salary_distribution_by_experience_bucket(rows)
        else:
            labels, values = salary_distribution_by_group(rows, column)
        boxplot_kwargs = {
            "patch_artist": True,
            "widths": 0.45,
            "showmeans": True,
            "meanprops": {
                "marker": "D",
                "markerfacecolor": "#d62828",
                "markeredgecolor": "white",
                "markersize": 7,
            },
            "boxprops": {"facecolor": color, "edgecolor": "#264653", "linewidth": 1.3},
            "whiskerprops": {"color": "#264653", "linewidth": 1.2},
            "capprops": {"color": "#264653", "linewidth": 1.2},
            "medianprops": {"color": "#d62828", "linewidth": 2},
            "flierprops": {
                "marker": "o",
                "markersize": 2.5,
                "markerfacecolor": "#6d597a",
                "markeredgecolor": "#6d597a",
                "alpha": 0.25,
            },
        }
        try:
            axis.boxplot(
                values,
                tick_labels=labels,
                **boxplot_kwargs,
            )
        except TypeError:
            axis.boxplot(
                values,
                labels=labels,
                **boxplot_kwargs,
            )
        axis.set_title(title)
        axis.set_ylabel("Зарплата")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.3)
    save_current_figure("boxplots.png")

    selected_categorical = [
        "education_level",
        "company_size",
        "remote_work",
        "job_title",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    category_colors = ["#5c80bc", "#e76f51", "#43aa8b", "#f9c74f"]
    for axis, column, color in zip(axes.flat, selected_categorical, category_colors):
        group_rows = group_salary_statistics(rows, column)
        if column == "job_title":
            group_rows = group_rows[:8]
        labels = [
            str(localize_value(column, row[column])) for row in reversed(group_rows)
        ]
        values = [float(row["mean_salary"]) for row in reversed(group_rows)]
        bars = axis.barh(labels, values, color=color, edgecolor="white")
        axis.set_title(f"Средняя зарплата по признаку «{label_for(column)}»")
        axis.set_xlabel("Средняя зарплата")
        axis.set_ylabel(label_for(column))
        axis.set_xlim(0, max(values) * 1.18)
        for bar, value in zip(bars, values):
            axis.text(
                value + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                format_number(value),
                va="center",
                fontsize=8,
            )
    save_current_figure("categorical_counts.png")

    corr_values = [
        [float(item[target]) for target in NUMERIC_COLUMNS]
        for item in correlation_matrix(rows)
    ]
    plt.figure(figsize=(7, 6))
    image = plt.imshow(corr_values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(image, label="Коэффициент корреляции")
    plt.xticks(
        range(len(NUMERIC_COLUMNS)),
        [label_for(column) for column in NUMERIC_COLUMNS],
        rotation=30,
    )
    plt.yticks(
        range(len(NUMERIC_COLUMNS)), [label_for(column) for column in NUMERIC_COLUMNS]
    )
    for row_index, row_values in enumerate(corr_values):
        for col_index, value in enumerate(row_values):
            plt.text(col_index, row_index, f"{value:.2f}", ha="center", va="center")
    plt.title("Тепловая карта корреляций")
    save_current_figure("correlation_heatmap.png")

    scatter_pairs = [
        ("experience_years", "salary"),
        ("skills_count", "salary"),
        ("certifications", "salary"),
    ]
    sampled_rows = sample_rows(rows, 5000)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, (source, target) in zip(axes.flat, scatter_pairs):
        axis.scatter(
            [row[source] for row in sampled_rows],
            [row[target] for row in sampled_rows],
            alpha=0.2,
            s=10,
            color="#f58518",
        )
        axis.set_title(f"{label_for(source)} и {label_for(target)}")
        axis.set_xlabel(label_for(source))
        axis.set_ylabel(label_for(target))
    save_current_figure("scatter_plots.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    line_panels = [
        ("experience_years", "#277da1", "Средняя зарплата по стажу"),
        ("skills_count", "#f3722c", "Средняя зарплата по числу навыков"),
        ("certifications", "#90be6d", "Средняя зарплата по числу сертификатов"),
    ]
    for axis, (column, color, title) in zip(axes.flat[:3], line_panels):
        stats_rows = mean_salary_by_numeric_value(rows, column)
        x_values = [item["value"] for item in stats_rows]
        y_values = [item["mean_salary"] for item in stats_rows]
        axis.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2,
            markersize=4,
            color=color,
        )
        axis.fill_between(x_values, y_values, color=color, alpha=0.12)
        axis.set_title(title)
        axis.set_xlabel(label_for(column))
        axis.set_ylabel("Средняя зарплата")
        axis.set_xticks(x_values)
        axis.grid(alpha=0.3)

    heatmap_axis = axes.flat[3]
    exp_skill_salary: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for row in rows:
        exp_skill_salary[(row["experience_years"], row["skills_count"])].append(
            row["salary"]
        )
    x_values = list(
        range(
            EXPECTED_RANGES["skills_count"][0], EXPECTED_RANGES["skills_count"][1] + 1
        )
    )
    y_values = list(
        range(
            EXPECTED_RANGES["experience_years"][0],
            EXPECTED_RANGES["experience_years"][1] + 1,
        )
    )
    grid = []
    for exp in y_values:
        grid_row = []
        for skill in x_values:
            salaries = exp_skill_salary.get((exp, skill), [])
            grid_row.append(statistics.mean(salaries) if salaries else float("nan"))
        grid.append(grid_row)
    image = heatmap_axis.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
    plt.colorbar(image, ax=heatmap_axis, label="Средняя зарплата")
    heatmap_axis.set_title("Средняя зарплата: стаж и навыки")
    heatmap_axis.set_xlabel("Количество навыков")
    heatmap_axis.set_ylabel("Опыт работы, лет")
    heatmap_axis.set_xticks(range(len(x_values)))
    heatmap_axis.set_xticklabels(x_values)
    heatmap_axis.set_yticks(range(len(y_values)))
    heatmap_axis.set_yticklabels(y_values)

    fig.suptitle(
        "Агрегированные зависимости зарплаты от числовых признаков", fontsize=14
    )
    save_current_figure("pairplot_numeric.png")

    print_title("Визуализация")
    print("Графики сохранены в:")
    for path in saved_paths:
        print(path)

    return saved_paths


def main() -> None:
    csv_path = find_cached_dataset_csv()
    rows = load_dataset(csv_path)

    print_console_summary()
    print_dataset_overview(rows, csv_path)
    print_quality_report(rows)
    print_numeric_report(rows)
    print_categorical_report(rows)
    print_correlation_report(rows)
    print_grouping_report(rows)
    print_interpretation(rows)
    print_plot_descriptions()
    save_plots(rows)


if __name__ == "__main__":
    main()
