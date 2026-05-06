import numpy as np


class PairwiseDistanceCalculator:
    def __init__(self, vectors_1: np.ndarray,
                 vectors_2: np.ndarray):
        self.vectors_1 = vectors_1
        self.vectors_2 = vectors_2

        self.__n_1 = 0
        self.__n_2 = 0

    @property
    def n_1(self) -> int:
        self.__n_1 = len(self.vectors_1)
        return self.__n_1

    @property
    def n_2(self) -> int:
        self.__n_2 = len(self.vectors_2)
        return self.__n_2

    def compute_distance_two_loop(self) -> np.ndarray:
        result = np.zeros((self.n_1, self.n_2))
        for i in range(0, self.n_1):
            for j in range(0, self.n_2):
                result[i, j] = np.sqrt(np.sum(
                    (self.vectors_1[i] - self.vectors_2[j]) ** 2
                ))
        return result

    def compute_distance_one_loop(self) -> np.ndarray:
        result = np.zeros((self.n_1, self.n_2))
        for j in range(0, self.n_2):
            result[:, j] = np.sqrt(np.sum(
                (self.vectors_1 - self.vectors_2[j]) ** 2,
                axis=1
            ))
        return result

    def compute_distance_no_loop(self) -> np.ndarray:
        v2 = np.sum(self.vectors_1 ** 2, axis=1).reshape((self.n_1, 1))
        vw = self.vectors_1 @ self.vectors_2.T
        w2 = np.sum(self.vectors_2 ** 2, axis=1)
        result = v2 - 2 * vw + w2
        return np.sqrt(result)