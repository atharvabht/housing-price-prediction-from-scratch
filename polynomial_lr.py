import numpy as np

class PolynomialRegression:
    def __init__(self, degree=2, l2=0.0):
        self.degree = degree
        self.l2 = l2

    def _poly(self, X):
        return np.column_stack([X**i for i in range(1, self.degree+1)])

    def fit(self, X, y):
        Z = self._poly(X)
        Z = np.c_[np.ones(len(Z)), Z]

        I = np.eye(Z.shape[1])
        I[0,0] = 0

        self.beta = np.linalg.inv(Z.T @ Z + self.l2*I) @ Z.T @ y

    def predict(self, X):
        Z = self._poly(X)
        Z = np.c_[np.ones(len(Z)), Z]
        return Z @ self.beta
