from math import sin, sqrt, factorial
import numpy as np
import matplotlib.pyplot as plt



def diff_table(ys):
    n = len(ys)
    d = [list(ys)]
    for k in range(1, n):
        d.append([d[k-1][i+1] - d[k-1][i] for i in range(n - k)])
    return d


def print_table(xs, ys):
    d = diff_table(ys)
    n = len(xs)
    print("\nТаблица конечных разностей:")
    header = f"{'x':>8}  {'y':>10}" + "".join(f"  {'Δ^'+str(k)+'y':>10}" for k in range(1, n))
    print(header)
    print("-" * len(header))
    for i in range(n):
        row = f"{xs[i]:>8.4f}  {ys[i]:>10.4f}"
        for k in range(1, n):
            row += f"  {d[k][i]:>10.4f}" if i < len(d[k]) else f"  {'':>10}"
        print(row)
    return d



def lagrange(xs, ys, x):
    n = len(xs)
    result = 0
    for i in range(n):
        li = 1
        for j in range(n):
            if i != j:
                li *= (x - xs[j]) / (xs[i] - xs[j])
        result += ys[i] * li
    return result


def newton_forward(xs, ys, x):
    d = diff_table(ys)
    h = xs[1] - xs[0]
    t = (x - xs[0]) / h
    result = ys[0]
    prod = 1
    for k in range(1, len(xs)):
        prod *= (t - (k - 1))
        result += prod / factorial(k) * d[k][0]
    return result


def newton_backward(xs, ys, x):
    d = diff_table(ys)
    h = xs[1] - xs[0]
    t = (x - xs[-1]) / h
    result = ys[-1]
    prod = 1
    for k in range(1, len(xs)):
        prod *= (t + (k - 1))
        result += prod / factorial(k) * d[k][-1]
    return result


def gauss(xs, ys, x):
    d = diff_table(ys)
    n = len(xs)
    h = xs[1] - xs[0]
    c = n // 2
    t = (x - xs[c]) / h

    result = ys[c]
    if t >= 0:
        result += t * d[1][c]
        prod = t
        for k in range(2, n):
            prod *= (t - k//2) if k % 2 == 0 else (t + (k-1)//2)
            idx = c - k//2 + (1 if k % 2 == 0 else 0)
            if 0 <= idx < len(d[k]):
                result += prod / factorial(k) * d[k][idx]
    else:
        result += t * d[1][c - 1]
        prod = t
        for k in range(2, n):
            prod *= (t + k//2) if k % 2 == 0 else (t - (k-1)//2)
            idx = c - k//2 - (0 if k % 2 == 0 else 1)
            if 0 <= idx < len(d[k]):
                result += prod / factorial(k) * d[k][idx]
    return result


def read_keyboard():
    x = float(input("Точка интерполяции: "))
    xs, ys = [], []
    print("Вводите узлы 'x y', для завершения — stop:")
    while True:
        line = input().strip()
        if line == "stop":
            break
        parts = line.split()
        if len(parts) == 2:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        else:
            print("! Нужно два числа через пробел")
    return x, xs, ys


def read_file():
    while True:
        fname = input("Имя файла: ").strip()
        try:
            lines = [l.strip() for l in open(fname) if l.strip()]
            x = float(lines[0])
            xs, ys = [], []
            for line in lines[1:]:
                a, b = line.split()
                xs.append(float(a))
                ys.append(float(b))
            return x, xs, ys
        except FileNotFoundError:
            print("! Файл не найден")
        except Exception as e:
            print(f"! Ошибка: {e}")
            if input("Попробовать другой? [y/n]: ").lower() != "y":
                return None, None, None


def read_function():
    funcs = {"1": (sin, "sin(x)"), "2": (sqrt, "sqrt(x)")}
    print("1. sin(x)  2. sqrt(x)")
    while (ch := input("Выберите [1/2]: ").strip()) not in funcs:
        print("! Некорректный ввод")
    f, name = funcs[ch]
    n  = int(input("Количество узлов: "))
    x0 = float(input("x0: "))
    xn = float(input("xn: "))
    h  = (xn - x0) / (n - 1)
    xs = [x0 + h * i for i in range(n)]
    ys = [f(xi) for xi in xs]
    print(f"Узлы для {name}:")
    for xi, yi in zip(xs, ys):
        print(f"  {xi:.4f}  {yi:.6f}")
    x = float(input("Точка интерполяции: "))
    return x, xs, ys


def validate(xs, ys):
    if len(xs) < 2:           return "Нужно хотя бы 2 узла"
    if len(set(xs)) < len(xs): return "Узлы x не должны совпадать"
    if xs != sorted(xs):       return "Узлы x должны быть по возрастанию"
    return None


def equidistant(xs):
    h = xs[1] - xs[0]
    return all(abs(xs[i] - xs[i-1] - h) < 1e-9 for i in range(2, len(xs)))


def solve(xs, ys, x):
    n = len(xs)
    print_table(xs, ys)

    eq = equidistant(xs)
    h  = xs[1] - xs[0] if eq else None

    methods = [("Лагранж", lagrange(xs, ys, x))]

    if eq:
        t_fwd = (x - xs[0]) / h
        if t_fwd <= n / 2:
            methods.append((f"Ньютон вперёд (t={t_fwd:.3f})", newton_forward(xs, ys, x)))
        else:
            t_bwd = (x - xs[-1]) / h
            methods.append((f"Ньютон назад (t={t_bwd:.3f})", newton_backward(xs, ys, x)))

        if n % 2 == 1:
            methods.append((f"Гаусс (t={(x-xs[n//2])/h:.3f})", gauss(xs, ys, x)))
        else:
            print("! Гаусс: нужно нечётное число узлов")
    else:
        print("! Узлы неравноотстоящие — Ньютон и Гаусс не применяются")

    print(f"\nРезультаты для x = {x}:")
    print("-" * 45)
    for name, val in methods:
        print(f"  {name}: {val:.6f}")
    print("-" * 45)

    fig, ax = plt.subplots(figsize=(9, 5))
    xp = np.linspace(xs[0], xs[-1], 500)


    ax.plot(xp, [lagrange(xs, ys, xi) for xi in xp],
            color="tab:blue", label="Интерполяционный многочлен", linewidth=2)

    ax.scatter(xs, ys, color="black", zorder=5, s=50, label="Узлы интерполяции")

    ax.scatter([x], [lagrange(xs, ys, x)], color="tab:red",
               zorder=6, marker="*", s=200, label=f"x = {x}")

    ax.set_title(f"Интерполяция (вариант 5), x = {x}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("plot.png", dpi=130)
    plt.show()

def main():
    while True:
        print("\nВвод данных:  a — клавиатура  b — файл  c — функция")
        ch = input("Выбор: ").strip().lower()

        if ch == "a":
            x, xs, ys = read_keyboard()
        elif ch == "b":
            x, xs, ys = read_file()
            if xs is None:
                continue
        elif ch == "c":
            x, xs, ys = read_function()
        else:
            print("! Введите a, b или c")
            continue

        err = validate(xs, ys)
        if err:
            print(f"! {err}")
            continue

        if not (xs[0] <= x <= xs[-1]):
            print(f"! Предупреждение: экстраполяция (x вне [{xs[0]}, {xs[-1]}])")

        solve(xs, ys, x)
        break


if __name__ == "__main__":
    main()