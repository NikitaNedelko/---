from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


GENRE_OPTIONS = [
    "action",
    "rpg",
    "shooter",
    "strategy",
    "simulation",
    "survival",
    "sandbox",
    "racing",
    "moba",
    "puzzle",
    "story",
    "open_world",
]

MODE_OPTIONS = ["single", "coop", "multiplayer", "any"]
DIFFICULTY_OPTIONS = ["easy", "medium", "hard", "any"]
FOCUS_OPTIONS = ["story", "competitive", "relax", "any"]


@dataclass(frozen=True)
class Game:
    name: str
    genres: frozenset[str]
    modes: frozenset[str]
    difficulty: str
    focus_tags: frozenset[str]
    price_rub: int
    ram_gb: int
    cpu_level: int
    gpu_level: int
    storage_gb: int


@dataclass(frozen=True)
class UserProfile:
    preferred_genres: frozenset[str]
    preferred_mode: str
    preferred_difficulty: str
    focus: str
    budget_rub: int
    free_only: bool
    ram_gb: int
    cpu_level: int
    gpu_level: int


@dataclass(frozen=True)
class Recommendation:
    game: Game
    score: int
    reasons: tuple[str, ...]


def _game(
    name: str,
    genres: Iterable[str],
    modes: Iterable[str],
    difficulty: str,
    focus_tags: Iterable[str],
    price_rub: int,
    ram_gb: int,
    cpu_level: int,
    gpu_level: int,
    storage_gb: int,
) -> Game:
    return Game(
        name=name,
        genres=frozenset(genres),
        modes=frozenset(modes),
        difficulty=difficulty,
        focus_tags=frozenset(focus_tags),
        price_rub=price_rub,
        ram_gb=ram_gb,
        cpu_level=cpu_level,
        gpu_level=gpu_level,
        storage_gb=storage_gb,
    )


GAMES: tuple[Game, ...] = (
    _game(
        "Stardew Valley",
        ["simulation", "rpg"],
        ["single", "coop"],
        "easy",
        ["relax"],
        449,
        4,
        1,
        1,
        2,
    ),
    _game(
        "Terraria",
        ["action", "survival", "sandbox"],
        ["single", "coop"],
        "medium",
        ["relax"],
        385,
        4,
        1,
        1,
        1,
    ),
    _game(
        "Hades",
        ["action", "rpg"],
        ["single"],
        "hard",
        ["story"],
        710,
        8,
        2,
        2,
        15,
    ),
    _game(
        "Baldur's Gate 3",
        ["rpg", "story"],
        ["single", "coop"],
        "medium",
        ["story"],
        1999,
        16,
        4,
        4,
        150,
    ),
    _game(
        "Counter-Strike 2",
        ["shooter"],
        ["multiplayer"],
        "medium",
        ["competitive"],
        0,
        8,
        2,
        2,
        60,
    ),
    _game(
        "VALORANT",
        ["shooter"],
        ["multiplayer"],
        "medium",
        ["competitive"],
        0,
        8,
        2,
        2,
        45,
    ),
    _game(
        "Dota 2",
        ["moba", "strategy"],
        ["multiplayer"],
        "hard",
        ["competitive"],
        0,
        8,
        2,
        2,
        60,
    ),
    _game(
        "League of Legends",
        ["moba"],
        ["multiplayer"],
        "medium",
        ["competitive"],
        0,
        4,
        1,
        1,
        30,
    ),
    _game(
        "Genshin Impact",
        ["rpg", "action", "open_world"],
        ["single", "coop"],
        "medium",
        ["story"],
        0,
        8,
        2,
        2,
        100,
    ),
    _game(
        "Elden Ring",
        ["rpg", "action", "open_world"],
        ["single", "coop"],
        "hard",
        ["story"],
        2499,
        16,
        4,
        4,
        60,
    ),
    _game(
        "Minecraft",
        ["sandbox", "survival", "simulation"],
        ["single", "coop", "multiplayer"],
        "easy",
        ["relax"],
        1590,
        8,
        2,
        2,
        8,
    ),
    _game(
        "Forza Horizon 5",
        ["racing", "open_world"],
        ["single", "multiplayer"],
        "medium",
        ["relax"],
        3499,
        16,
        4,
        4,
        110,
    ),
    _game(
        "The Witcher 3",
        ["rpg", "story", "open_world"],
        ["single"],
        "medium",
        ["story"],
        1299,
        8,
        3,
        3,
        50,
    ),
    _game(
        "Portal 2",
        ["puzzle", "story"],
        ["single", "coop"],
        "easy",
        ["story"],
        385,
        4,
        1,
        1,
        8,
    ),
    _game(
        "Apex Legends",
        ["shooter", "action"],
        ["multiplayer"],
        "hard",
        ["competitive"],
        0,
        8,
        3,
        3,
        75,
    ),
    _game(
        "Cyberpunk 2077",
        ["rpg", "story", "open_world", "action"],
        ["single"],
        "hard",
        ["story"],
        2999,
        16,
        4,
        4,
        70,
    ),
)


class GameExpertSystem:
    def __init__(self, games: Iterable[Game] = GAMES):
        self.games = tuple(games)

    @staticmethod
    def _is_compatible(game: Game, profile: UserProfile) -> tuple[bool, list[str]]:
        problems: list[str] = []

        if profile.free_only and game.price_rub > 0:
            problems.append("требуется только бесплатная игра")

        if game.price_rub > profile.budget_rub:
            problems.append(f"цена {game.price_rub} ₽ выше бюджета {profile.budget_rub} ₽")

        if profile.ram_gb < game.ram_gb:
            problems.append(f"нужно минимум {game.ram_gb} GB RAM")

        if profile.cpu_level < game.cpu_level:
            problems.append(f"нужен CPU уровня {game.cpu_level}+")

        if profile.gpu_level < game.gpu_level:
            problems.append(f"нужна GPU уровня {game.gpu_level}+")

        return (len(problems) == 0, problems)

    @staticmethod
    def _score(game: Game, profile: UserProfile) -> tuple[int, list[str]]:
        score = 0
        reasons: list[str] = []
        matched_preferences = 0 

        genre_matches = sorted(game.genres.intersection(profile.preferred_genres))
        if genre_matches:
            score += 3 * len(genre_matches)
            matched_preferences += len(genre_matches)
            reasons.append("совпали жанры: " + ", ".join(genre_matches))

        if profile.preferred_mode != "any" and profile.preferred_mode in game.modes:
            score += 2
            matched_preferences += 1
            reasons.append(f"подходит режим: {profile.preferred_mode}")

        if profile.preferred_difficulty != "any" and profile.preferred_difficulty == game.difficulty:
            score += 2
            matched_preferences += 1
            reasons.append(f"подходит сложность: {game.difficulty}")

        if profile.focus != "any" and profile.focus in game.focus_tags:
            score += 2
            matched_preferences += 1
            reasons.append(f"фокус интереса: {profile.focus}")

        if matched_preferences == 0:
            return 0, []

        if game.price_rub == 0:
            score += 1
            reasons.append("бесплатная игра")
        elif profile.budget_rub - game.price_rub <= 500:
            score += 1
            reasons.append("цена близка к заданному бюджету")

        return score, reasons

    def recommend(self, profile: UserProfile, top_n: int = 5) -> list[Recommendation]:
        ranked: list[Recommendation] = []

        for game in self.games:
            compatible, _ = self._is_compatible(game, profile)
            if not compatible:
                continue

            score, reasons = self._score(game, profile)
            if score <= 0:
                continue

            ranked.append(Recommendation(game=game, score=score, reasons=tuple(reasons)))

        ranked.sort(key=lambda rec: (-rec.score, rec.game.price_rub, rec.game.name))
        return ranked[:top_n]

    def explain_rejections(self, profile: UserProfile) -> list[str]:
        explanations: list[str] = []
        for game in self.games:
            compatible, problems = self._is_compatible(game, profile)
            if not compatible:
                explanations.append(f"- {game.name}: " + "; ".join(problems))
        return explanations


def _print_options(options: list[str]) -> None:
    for index, value in enumerate(options, 1):
        print(f"  {index}. {value}")


def _read_int(prompt: str, min_value: int = 0, max_value: int | None = None) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw:
            print("Введите число.")
            continue
        if not raw.isdigit():
            print("Неверный формат, нужно целое число.")
            continue

        value = int(raw)
        if value < min_value:
            print(f"Значение должно быть не меньше {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"Значение должно быть не больше {max_value}.")
            continue
        return value


def _read_choice(prompt: str, options: list[str]) -> str:
    while True:
        print(prompt)
        _print_options(options)
        selected = input("Выберите номер: ").strip()
        if not selected.isdigit():
            print("Введите номер варианта.")
            continue

        idx = int(selected)
        if idx < 1 or idx > len(options):
            print("Номер вне диапазона.")
            continue
        return options[idx - 1]


def _read_multi_choice(prompt: str, options: list[str]) -> frozenset[str]:
    while True:
        print(prompt)
        _print_options(options)
        raw = input("Введите номера через запятую (пример: 1,3,5): ").strip()
        if not raw:
            print("Нужно выбрать хотя бы один жанр.")
            continue

        parts = [part.strip() for part in raw.split(",")]
        if any(not part.isdigit() for part in parts):
            print("Разрешены только номера, разделенные запятой.")
            continue

        indexes = [int(part) for part in parts]
        if any(index < 1 or index > len(options) for index in indexes):
            print("Один или несколько номеров вне диапазона.")
            continue

        values = {options[index - 1] for index in indexes}
        return frozenset(values)


def collect_user_profile() -> UserProfile:
    print("Экспертная система подбора видеоигр")
    print("Введите предпочтения и параметры ПК.\n")

    preferred_genres = _read_multi_choice("Предпочитаемые жанры:", GENRE_OPTIONS)
    preferred_mode = _read_choice("Предпочтительный режим игры:", MODE_OPTIONS)
    preferred_difficulty = _read_choice("Желаемая сложность:", DIFFICULTY_OPTIONS)
    focus = _read_choice("Фокус интереса:", FOCUS_OPTIONS)

    budget_rub = _read_int("Бюджет в рублях (0, если только free-to-play): ", min_value=0)
    free_only_answer = _read_choice("Нужны только бесплатные игры?", ["yes", "no"])
    free_only = free_only_answer == "yes"

    ram_gb = _read_int("Объем RAM (GB): ", min_value=2, max_value=128)
    cpu_level = _read_int("Уровень CPU (1-5): ", min_value=1, max_value=5)
    gpu_level = _read_int("Уровень GPU (1-5): ", min_value=1, max_value=5)

    return UserProfile(
        preferred_genres=preferred_genres,
        preferred_mode=preferred_mode,
        preferred_difficulty=preferred_difficulty,
        focus=focus,
        budget_rub=budget_rub,
        free_only=free_only,
        ram_gb=ram_gb,
        cpu_level=cpu_level,
        gpu_level=gpu_level,
    )


def print_recommendations(recommendations: list[Recommendation]) -> None:
    print("\nРекомендации:")
    for index, recommendation in enumerate(recommendations, 1):
        game = recommendation.game
        print(
            f"{index}. {game.name} | score={recommendation.score} | "
            f"цена={game.price_rub} ₽ | требования: RAM {game.ram_gb} GB, "
            f"CPU {game.cpu_level}+, GPU {game.gpu_level}+"
        )
        for reason in recommendation.reasons:
            print(f"   - {reason}")


def main() -> None:
    profile = collect_user_profile()
    system = GameExpertSystem()
    recommendations = system.recommend(profile)

    if recommendations:
        print_recommendations(recommendations)
        return

    print("\nПодходящих игр не найдено по заданным ограничениям.")
    print("Основные причины отсева:")
    for line in system.explain_rejections(profile)[:8]:
        print(line)


if __name__ == "__main__":
    main()
