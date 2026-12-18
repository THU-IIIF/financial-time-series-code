# 第2章正文代码清单
import pandas as pd

raw_price = pd.Series([98, 99, 100, 100, 50, 52, 55, 58, 60, 62])
adj_price = pd.Series([49, 49.5, 50, 50, 50, 52, 55, 58, 60, 62])

ma_raw = raw_price.rolling(window=5).mean()
ma_adj = adj_price.rolling(window=5).mean()

print(pd.DataFrame({"raw_MA5": ma_raw, "adjusted_MA5": ma_adj}))
# raw_MA5 会在除权日附近出现虚假的大幅跳降，
# adjusted_MA5 则保持平滑连续，更真实地反映趋势
