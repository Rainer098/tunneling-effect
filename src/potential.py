"""Прямоугольный потенциальный барьер."""
import numpy as np

class PotentialBarrier:
    def __init__(self, V0, a):
        assert V0 >= 0, "V0 не может быть отрицательным"
        assert a > 0, "ширина барьера должна быть положительной"
        self.V0 = float(V0)
        self.a = float(a)

    def value(self, x: np.ndarray) -> np.ndarray:  # <--- ТУТ ЗАМЕНИЛИ
        x = np.asarray(x)
        return np.where((x > 0) & (x < self.a), self.V0, 0.0)