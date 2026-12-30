"""
fig2_optimal_strategy.py

Построение 3D-поверхностей оптимальных стратегий в билинейной
дифференциальной игре качества.

Первый игрок:
    u(x, y) = clip(((alpha1 - 1) * x - s2 * alpha2 * y) / (alpha1 * x), 0, 1)

Второй игрок:
    v(x, y) = clip(((alpha2 - 1) * y - s1 * alpha1 * x) / (alpha2 * y), 0, 1)

Запуск:
    python fig2_optimal_strategy.py --show
    python fig2_optimal_strategy.py --only first
    python fig2_optimal_strategy.py --output-dir figures
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm


@dataclass(frozen=True)
class GameParams:
    """Параметры дифференциальной игры."""
    alpha1: float = 1.5
    alpha2: float = 1.5
    s1: float = 0.8
    s2: float = 0.8


def make_grid(
    n: int = 100,
    x_min: float = 0.1,
    x_max: float = 10.0,
    y_min: float = 0.1,
    y_max: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Создаёт сетку значений x и y в положительном ортанте.

    Начинаем с 0.1, чтобы избежать деления на ноль,
    так как x и y находятся в знаменателях.
    """
    x = np.linspace(x_min, x_max, n)
    y = np.linspace(y_min, y_max, n)
    X, Y = np.meshgrid(x, y)
    return X, Y


def compute_first_player_strategy(
    X: np.ndarray,
    Y: np.ndarray,
    params: GameParams,
) -> np.ndarray:
    """
    Оптимальная стратегия первого игрока-союзника.

    Формула совпадает с исходной короткой программой:
        u = (-x + alpha1*x - s2*alpha2*y) / (alpha1*x)
          = ((alpha1 - 1)*x - s2*alpha2*y) / (alpha1*x)
    """
    numerator = (params.alpha1 - 1.0) * X - params.s2 * params.alpha2 * Y
    denominator = params.alpha1 * X

    with np.errstate(divide="ignore", invalid="ignore"):
        U = numerator / denominator

    return np.clip(U, 0.0, 1.0)


def compute_second_player_strategy(
    X: np.ndarray,
    Y: np.ndarray,
    params: GameParams,
) -> np.ndarray:
    """
    Оптимальная стратегия второго игрока-противника.

    Аналогичная формула из условия dy/dt = 0 при u = 1:
        v = ((alpha2 - 1)*y - s1*alpha1*x) / (alpha2*y)
    """
    numerator = (params.alpha2 - 1.0) * Y - params.s1 * params.alpha1 * X
    denominator = params.alpha2 * Y

    with np.errstate(divide="ignore", invalid="ignore"):
        V = numerator / denominator

    return np.clip(V, 0.0, 1.0)


def plot_surface_3d(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    title: str,
    zlabel: str,
    colorbar_label: str,
    output_base: Path,
    show: bool = False,
    dpi: int = 300,
) -> None:
    """
    Строит 3D-поверхность и сохраняет её в PDF и PNG.

    output_base — путь без расширения, например:
        figures/optimal_strategy_first
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X,
        Y,
        Z,
        cmap=cm.viridis,
        linewidth=0.5,
        antialiased=True,
        edgecolor="k",
        alpha=0.9,
    )

    ax.set_xlabel("$x(t)$", fontsize=12, labelpad=10)
    ax.set_ylabel("$y(t)$", fontsize=12, labelpad=10)
    ax.set_zlabel(zlabel, fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=14, pad=15)

    fig.colorbar(
        surf,
        shrink=0.5,
        aspect=10,
        pad=0.1,
        label=colorbar_label,
    )

    ax.view_init(elev=30, azim=-135)

    output_base = Path(output_base)
    output_base.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_base.with_suffix(".pdf"),
        format="pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Построение рисунков оптимальных стратегий."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Каталог для сохранения рисунков (по умолчанию: figures).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=100,
        help="Число узлов сетки по каждой оси (по умолчанию: 100).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Показать графики на экране после сохранения.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI для PNG (по умолчанию: 300).",
    )
    parser.add_argument(
        "--only",
        choices=("first", "second", "both"),
        default="both",
        help="Какой рисунок строить: first, second или both.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = GameParams()

    X, Y = make_grid(n=args.n)

    U = compute_first_player_strategy(X, Y, params)
    V = compute_second_player_strategy(X, Y, params)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("first", "both"):
        plot_surface_3d(
            X,
            Y,
            U,
            title="Optimal Strategy of the First Allied Player",
            zlabel="$u(t, x, y)$",
            colorbar_label="Probability $u$",
            output_base=output_dir / "optimal_strategy_first",
            show=args.show,
            dpi=args.dpi,
        )

    if args.only in ("second", "both"):
        plot_surface_3d(
            X,
            Y,
            V,
            title="Optimal Strategy of the Second Player",
            zlabel="$v(t, x, y)$",
            colorbar_label="Probability $v$",
            output_base=output_dir / "optimal_strategy_second",
            show=args.show,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()