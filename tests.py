import numpy as np
from simple_lr import SimpleLinearRegression
from multiple_lr import MultipleLinearRegression
from polynomial_lr import PolynomialRegression
from ensemble import Ensemble


def test_simple_lr():
    X = np.array([1, 2, 3, 4])
    y = np.array([2, 4, 6, 8])
    model = SimpleLinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    assert np.allclose(preds, y, atol=1e-1)


def test_multiple_lr():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([2, 4, 6, 8])
    model = MultipleLinearRegression()
    model.fit_gd(X, y)
    preds = model.predict(X)
    assert np.allclose(preds, y, atol=1)


def test_polynomial():
    X = np.array([1, 2, 3, 4])
    y = X**2
    model = PolynomialRegression(2)
    model.fit(X, y)
    preds = model.predict(X)
    assert np.allclose(preds, y, atol=1)


def test_ensemble():
    preds = np.array([[1, 2], [2, 4], [3, 6]])
    y = np.array([2, 4, 6])
    e = Ensemble()
    e.fit(preds, y)
    p = e.predict(preds)
    assert np.allclose(p, y, atol=1e-1)


print("All tests passed")
