# 第2章正文代码清单
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

def robust_scale(x: np.ndarray) -> np.ndarray:
    """用中位数和MAD进行稳健标准化（对应正文MAD稳健标准化公式）"""
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return (x - med) / (1.4826 * mad + 1e-8)  # 1.4826使MAD在正态假设下与标准差量纲一致

def rolling_stat_features(returns: pd.Series, window: int = 60,
                           benchmark_returns: pd.Series = None) -> pd.DataFrame:
    """
    构造统计特征向量 X_t，仅使用[t-window+1, t]区间内的数据，
    避免未来信息泄露（参见"时间对齐"一节）
    """
    roll = returns.rolling(window)
    features = pd.DataFrame({
        'mu_t':    roll.mean(),
        'sigma_t': roll.std(),
        'skew_t':  returns.rolling(window).apply(lambda x: skew(x), raw=True),
        'kurt_t':  returns.rolling(window).apply(lambda x: kurtosis(x), raw=True),
        'q05_t':   roll.quantile(0.05),
        'q50_t':   roll.quantile(0.50),
        'q95_t':   roll.quantile(0.95),
    })
    if benchmark_returns is not None:
        features['rho_im_t'] = returns.rolling(window).corr(benchmark_returns)
    return features
