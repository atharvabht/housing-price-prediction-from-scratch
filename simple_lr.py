import numpy as np


class SimpleLinearRegression:
    
    def __init__(self, lr=0.01, decay=0.001, tol=1e-6, max_iter=5000):
        self.lr = lr
        self.decay = decay
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        self.w = 0.0
        self.b = 0.0
        self.losses = []

        n = len(y)

        for i in range(self.max_iter):
            lr = self.lr / (1 + self.decay * i)

            y_pred = self.w * X + self.b
            error = y_pred - y

            dw = (2 / n) * np.sum(error * X)
            db = (2 / n) * np.sum(error)

            self.w -= lr * dw
            self.b -= lr * db

            loss = np.mean(error ** 2)
            self.losses.append(loss)

            if i > 10 and abs(self.losses[-2] - self.losses[-1]) < self.tol:
                break

    def predict(self, X):
        return self.w * X + self.b
