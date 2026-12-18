# 第2章正文代码清单
import pandas as pd
import numpy as np

def build_return_features(df: pd.DataFrame, h: int = 5) -> pd.DataFrame:
    df = df.sort_values('date').copy()
    df['R_simple'] = df['close'].pct_change()                    # 简单收益率，式(2.1)
    df['r_log'] = np.log(df['close'] / df['close'].shift(1))     # 对数收益率，式(2.3)
    df[f'R_cum_{h}d'] = df['close'].pct_change(periods=h)         # h期简单累计收益率
    df[f'r_cum_{h}d'] = np.log(df['close'] / df['close'].shift(h))  # h期对数累计收益率
    return df

# 验证价格重构：P_T = P_0 * prod(1 + R_t)
def verify_reconstruction(prices: pd.Series) -> float:
    returns = prices.pct_change().dropna()
    reconstructed = prices.iloc[0] * (1 + returns).prod()
    return abs(reconstructed - prices.iloc[-1])  # 理论上应接近0（浮点误差范围内）
