# 第2章正文代码清单
import pandas as pd

def build_backward_adjusted(prices: pd.Series, actions: pd.DataFrame):
    """
    prices: 按日期升序排列的原始收盘价序列
    actions: 包含列 ['date', 'factor'] 的公司行为表，
             factor 为该除权日的调整因子 P_ex / P_prev
    """
    adj_price = prices.copy()
    cum_factor = 1.0
    # 从最新日期向历史日期回溯，逐步累乘复权因子
    for date in reversed(adj_price.index):
        if date in actions['date'].values:
            f = actions.loc[actions['date'] == date, 'factor'].iloc[0]
            cum_factor *= f
        adj_price.loc[date] = prices.loc[date] * cum_factor
    return adj_price
