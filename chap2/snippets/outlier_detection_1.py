# 第2章正文代码清单
import numpy as np
import pandas as pd

# returns: 一段日收益率序列 (pandas.Series)
def detect_outliers(returns: pd.Series):
    mu, sigma = returns.mean(), returns.std()
    z_score = (returns - mu) / sigma
    z_flag = z_score.abs() > 3

    q1, q3 = returns.quantile(0.25), returns.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_flag = (returns < lower) | (returns > upper)

    return pd.DataFrame({
        "return": returns,
        "z_score": z_score,
        "flag_by_zscore": z_flag,
        "flag_by_iqr": iqr_flag,
    })
