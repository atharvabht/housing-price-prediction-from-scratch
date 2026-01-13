from decimal import ROUND_CEILING
from doctest import REPORTING_FLAGS
import numpy as np
import pandas as pd
from config import RANDOM_SEED



# -------------------- METRICS --------------------

def rmse(y, y_pred):
    return np.sqrt(np.mean((y - y_pred) ** 2))


def mae(y, y_pred):
    return np.mean(np.abs(y - y_pred))


def mape(y, y_pred):
    return np.mean(np.abs((y - y_pred) / y)) * 100


def r2(y, y_pred):
    ssr = np.sum((y - y_pred) ** 2)
    sst = np.sum((y - np.mean(y)) ** 2)
    return 1 - ssr / sst


def adjusted_r2(y, y_pred, p):
    n = len(y)
    return 1 - (1 - r2(y, y_pred)) * (n - 1) / (n - p - 1)


# -------------------- IMPUTATION --------------------

def mean_impute(df, col):
    df = df.copy()
    df[col] = df[col].fillna(df[col].mean())
    return df


def median_impute(df, col):
    df = df.copy()
    df[col] = df[col].fillna(df[col].median())
    return df


# -------------------- OUTLIERS --------------------

def remove_outliers_iqr(df, col="price"):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    mask = (df[col] >= low) & (df[col] <= high)
    return df[mask], len(df) - mask.sum()


# -------------------- CONFIDENCE INTERVAL --------------------

def confidence_interval(y, y_pred, x):
    n = len(y)
    se = np.sqrt(np.sum((y - y_pred) ** 2) / (n - 2))
    x_bar = np.mean(x)
    Sxx = np.sum((x - x_bar) ** 2)
    t = 1.96
    return t * se * np.sqrt(1 / n + (x - x_bar) ** 2 / Sxx)


# -------------------- FEATURE ENGINEERING --------------------

def add_interaction_terms(df):
    df = df.copy()
    df["age_distance"] = df["age"] * df["distance_city"]
    df["bed_bath"] = df["bedrooms"] * df["bathrooms"]
    return df


# -------------------- VIF --------------------

def calculate_vif(X):
    vif = []
    for i in range(X.shape[1]):
        y = X[:, i]
        Xo = np.delete(X, i, axis=1)
        Xo = np.c_[np.ones(len(Xo)), Xo]
        beta = np.linalg.inv(Xo.T @ Xo) @ Xo.T @ y
        r2i = 1 - np.sum((y - Xo @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        vif.append(1 / (1 - r2i))
    return np.array(vif)


# -------------------- CROSS VALIDATION --------------------

def k_fold_cv(model, X, y, k=5):
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.permutation(len(X))

    folds = np.array_split(idx, k)
    scores = []

    for i in range(k):
        test = folds[i]
        train = np.hstack(folds[:i] + folds[i + 1:])

        model.fit_gd(X[train], y[train])
        p = model.predict(X[test])
        scores.append(rmse(y[test], p))

    return np.mean(scores)


# -------------------- FEATURE SELECTION --------------------

def forward_selection(X, y, names):
    sel = []
    rem = list(range(X.shape[1]))
    best = float("inf")

    while rem:
        scores = []
        for i in rem:
            f = sel + [i]
            b = np.linalg.inv(X[:, f].T @ X[:, f]) @ X[:, f].T @ y
            p = X[:, f] @ b
            scores.append((rmse(y, p), i))
        scores.sort()
        if scores[0][0] < best:
            best = scores[0][0]
            sel.append(scores[0][1])
            rem.remove(scores[0][1])
        else:
            break
    return [names[i] for i in sel]


def backward_elimination(X, y, names):
    sel = list(range(X.shape[1]))

    while len(sel) > 1:
        scores = []
        for i in sel:
            t = sel.copy()
            t.remove(i)
            b = np.linalg.inv(X[:, t].T @ X[:, t]) @ X[:, t].T @ y
            p = X[:, t] @ b
            scores.append((rmse(y, p), i))
        scores.sort()
        sel.remove(scores[0][1])
    return [names[i] for i in sel]


# -------------------- AIC / BIC --------------------

def aic(y, y_pred, k):
    n = len(y)
    rss = np.sum((y - y_pred) ** 2)
    return n * np.log(rss / n) + 2 * k


def bic(y, y_pred, k):
    n = len(y)
    rss = np.sum((y - y_pred) ** 2)
    return n * np.log(rss / n) + k * np.log(n)


# -------------------- LEARNING + VALIDATION CURVES --------------------

def validation_curve(X, y):
    from polynomial_lr import PolynomialRegression
    scores = []
    for d in range(1, 6):
        m = PolynomialRegression(d)
        m.fit(X, y)
        p = m.predict(X)
        scores.append(rmse(y, p))
    return scores


def learning_curve(X, y, degree):
    from polynomial_lr import PolynomialRegression
    sizes = [0.2, 0.4, 0.6, 0.8]
    errors = []

    for s in sizes:
        n = int(len(X) * s)
        m = PolynomialRegression(degree)
        m.fit(X[:n], y[:n])
        p = m.predict(X[n:])
        errors.append(rmse(y[n:], p))

    return errors


# -------------------- BOOTSTRAP --------------------

def bootstrap_metric(y, y_pred, metric, B=200):
    rng = np.random.default_rng(RANDOM_SEED)   # create once
    n = len(y)
    stats = []

    for _ in range(B):
        idx = rng.choice(n, n, replace=True)   # different sample each time
        stats.append(metric(y[idx], y_pred[idx]))

    return np.percentile(stats, [2.5, 97.5])

