import numpy as np
from data import generate_data
from ensemble import Ensemble
from utils import rmse, mae, mape, r2, bootstrap_metric
from polynomial_lr import PolynomialRegression
from multiple_lr import MultipleLinearRegression
from config import set_seed
set_seed()

df = generate_data().dropna()

x = df["area"].values
y = df["price"].values

x = (x - x.mean()) / x.std()
y = (y - y.mean()) / y.std()

# Models
linear = PolynomialRegression(1)
poly = PolynomialRegression(3)
mlr = MultipleLinearRegression(l2=10)

linear.fit(x, y)
poly.fit(x, y)
mlr.fit_gd(x.reshape(-1, 1), y)

p1 = linear.predict(x)
p2 = poly.predict(x)
p3 = mlr.predict(x.reshape(-1, 1))

print("Linear RMSE:", rmse(y, p1))
print("Polynomial RMSE:", rmse(y, p2))
print("Multiple RMSE:", rmse(y, p3))

# Ensemble
P = np.column_stack([p1, p2, p3])
ens = Ensemble()
ens.fit(P, y)
p_ens = ens.predict(P)

print("Ensemble RMSE:", rmse(y, p_ens))
print("Ensemble RMSE 95% CI:", bootstrap_metric(y, p_ens, rmse))
