# Исследование: T(E), T(a), T(V0) и ln(T) от a.
# Все картинки кладутся в results/ с dpi=300.
#
# Запуск: python research.py       (графики с запятыми)
#         python research.py --dot (графики с точками)

import argparse
import numpy as np
from src.solver import Params, SchrodingerSolver
from src.visualizer import Visualizer

# Увеличили размер области (L=100) и время симуляции (steps=10000)
RES = dict(
    sigma=4.0,
    x0=-20.0,
    L=200.0,      # Огромная область (от -100 до 100)
    N=4096,       # Много точек для точности
    dt=0.01,
    steps=6000,   # Время = 60. Волна успеет пройти барьер, но не ударится о края
)

def numeric_T(E, V0, a, verbose=False):
    """Прогон одной симуляции и возврат коэффициента прохождения T."""
    p = Params(V0=V0, a=a, E=E, **RES)
    s = SchrodingerSolver(p, save_every=RES["steps"])
    s.run(verbose=verbose)
    T, R, P = s.balance()
    return T

def analytic_T(E, V0, a):
    """Аналитическая формула для T."""
    if E < V0:
        kappa = np.sqrt(2 * (V0 - E))
        return 1.0 / (1.0 + V0 ** 2 * np.sinh(kappa * a) ** 2 / (4 * E * (V0 - E)))
    elif E > V0:
        k = np.sqrt(2 * (E - V0))
        return 1.0 / (1.0 + V0 ** 2 * np.sin(k * a) ** 2 / (4 * E * (E - V0)))
    else:
        return 1.0 / (1.0 + V0 * a ** 2 / 2.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dot", action="store_true", help="использовать точку вместо запятой")
    args = ap.parse_args()

    use_comma = not args.dot
    vis = Visualizer(x=np.array([0.0]), barrier=None, use_comma=use_comma)

    print("T(E)...")
    E_list = np.linspace(0.1, 2.0, 20)
    T_num = np.array([numeric_T(E, V0=1.0, a=0.5) for E in E_list])
    T_an = np.array([analytic_T(E, V0=1.0, a=0.5) for E in E_list])
    vis.plot_T_E(E_list, T_num, T_an, out_path="results/T_E.png")

    print("T(a)...")
    a_list = np.linspace(0.1, 1.5, 20)
    T_a = np.array([numeric_T(E=0.5, V0=1.0, a=a) for a in a_list])
    vis.plot_T_a(a_list, T_a, out_path="results/T_a.png")

    print("T(V0)...")
    V0_list = np.linspace(0.5, 2.0, 20)
    T_V0 = np.array([numeric_T(E=0.5, V0=V0, a=0.5) for V0 in V0_list])
    vis.plot_T_V0(V0_list, T_V0, out_path="results/T_V0.png")

    print("ln(T) от a...")
    vis.plot_ln_T_a(a_list, T_a, out_path="results/lnT_a.png")

    print("всё, графики в results/")

if __name__ == "__main__":
    main()