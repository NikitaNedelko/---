import math


# Значения диапазона [0.1; 0.6], по которым нужно вычислять функцию.
RANGE_VALUES = [step / 10 for step in range(1, 7)]
EXPECTED_CHECK_VALUE = 0.54220


def calculate_f(x: float) -> float:
    # Для логарифма допустимы только положительные значения x.
    if x <= 0:
        raise ValueError("x must be greater than 0")

    # Формула варианта 15:
    # F(x) = |x * ln(x) - 4/7| * sqrt(x) / (e^(4x - 1.1))^(1/5)
    numerator = abs(x * math.log(x) - 4 / 7) * math.sqrt(x)
    denominator = math.exp(4 * x - 1.1) ** (1 / 5)
    return numerator / denominator


def with_for() -> float:
    # Сохраняем значения F(x) в список, затем суммируем их.
    values = []

    for x in RANGE_VALUES:
        values.append(calculate_f(x))

    return sum(values)


def with_while() -> float:
    # Повторяем ту же задачу, но через цикл while.
    values = []
    index = 0

    while index < len(RANGE_VALUES):
        values.append(calculate_f(RANGE_VALUES[index]))
        index += 1

    return sum(values)


class Product:
    # Класс описывает товар: название, цену и количество на складе.
    def __init__(self, name: str, price: float, quantity: int) -> None:
        if not name.strip():
            raise ValueError("name must not be empty")
        if price < 0:
            raise ValueError("price must not be negative")
        if quantity < 0:
            raise ValueError("quantity must not be negative")

        self.name = name
        self.price = price
        self.quantity = quantity

    def total_cost(self) -> float:
        return self.price * self.quantity

    def restock(self, amount: int) -> None:
        if amount <= 0:
            raise ValueError("restock amount must be greater than 0")

        self.quantity += amount

    def sell(self, amount: int) -> None:
        if amount <= 0:
            raise ValueError("sell amount must be greater than 0")
        if amount > self.quantity:
            raise ValueError("not enough items in stock")

        self.quantity -= amount

    def info(self) -> str:
        return (
            f"Product(name='{self.name}', price={self.price:.2f}, "
            f"quantity={self.quantity}, total_cost={self.total_cost():.2f})"
        )


def main() -> None:
    # Демонстрация всех частей лабораторной работы.
    value_at_half = calculate_f(0.5)
    sum_for = with_for()
    sum_while = with_while()

    products = [
        Product("Notebook", 120.50, 10),
        Product("Pen", 35.90, 25),
        Product("Backpack", 2490.00, 4),
    ]

    products[0].sell(3)
    products[1].restock(5)
    products[2].sell(1)

    print("Лабораторная работа №1, вариант 15")
    print(f"Значение F(0.5) = {value_at_half:.5f}")
    print(f"Контрольное значение = {EXPECTED_CHECK_VALUE:.5f}")
    print(f"Сумма значений через for = {sum_for:.5f}")
    print(f"Сумма значений через while = {sum_while:.5f}")
    print(
        "Суммы совпадают: "
        f"{math.isclose(sum_for, sum_while, rel_tol=1e-12)}"
    )
    print()
    print("Демонстрация работы класса Product:")

    for product in products:
        print(product.info())


if __name__ == "__main__":
    main()
