import polars as pl
from jdf.dataframe import DataFrame

import pandas as pd

import pandas as pd
import numpy as np

# Parameters
stocks = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
features = ["open", "high", "low", "close"]
start = "2025-01-01 09:30"
end = "2025-01-01 16:00"  # single day, US market hours
freq = "1min"

# Generate time index
times = pd.date_range(start=start, end=end, freq=freq)

# Create DataFrame
data = []
rng = np.random.default_rng(42)

for stock in stocks:
    base_price = rng.uniform(100, 300)  # random starting price per stock
    for t in times:
        # simulate OHLC as small variations around a base price
        open_ = base_price + rng.normal(0, 0.5)
        high = open_ + abs(rng.normal(0, 0.3))
        low = open_ - abs(rng.normal(0, 0.3))
        close = low + (high - low) * rng.random()
        data.append((t, stock, open_, high, low, close))

df = pd.DataFrame(data, columns=["datetime", "symbol"] + features)
dfp = pl.from_pandas(df)

from jdf.converters import from_polars


frame = from_polars(dfp)

import jax.numpy as jnp
from jax.numpy import ndarray
from jdf.ops import op

import jax
import jax.numpy as jnp

@op
def resid(X: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
    """
    Compute OLS residuals using Cholesky decomposition.
    Y - y_pred where y_pred = X @ beta, and beta solves (X^T X) beta = X^T Y.

    Parameters
    ----------
    X : array (n_samples, n_features)
        Predictor matrix.
    Y : array (n_samples,) or (n_samples, n_targets)
        Response vector or matrix.

    Returns
    -------
    residuals : array, same shape as Y
    """
    XtX = X.T @ X
    XtY = X.T @ Y

    # Cholesky decomposition
    L = jnp.linalg.cholesky(XtX)

    # Solve L z = XtY
    z = jax.scipy.linalg.solve_triangular(L, XtY, lower=True)

    # Solve L^T beta = z
    beta = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)

    # Predictions and residuals
    y_pred = X @ beta
    return Y - y_pred

from jdf.expression import col


frame1 = frame.with_columns([
    resid(["open","close"],"high").over("datetime").alias("resid"),
    resid(["open","high"],"close").over("datetime").alias("resid1")
])

print(frame1.collect().head(10))

print(frame1.get_stable_hlo())