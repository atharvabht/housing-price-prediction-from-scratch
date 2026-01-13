import numpy as np

class Ensemble:
    def fit(self, preds, y):
        X = np.c_[np.ones(len(preds)), preds]
        self.w = np.linalg.inv(X.T @ X) @ X.T @ y

    def predict(self, preds):
        X = np.c_[np.ones(len(preds)), preds]
        return X @ self.w
