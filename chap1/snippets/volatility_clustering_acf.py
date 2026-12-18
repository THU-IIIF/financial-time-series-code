# 第1章正文代码清单
import akshare as ak
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt

df = ak.stock_zh_index_daily(symbol="sh000001")
df = df[df['date'].astype(str) >= "2016-01-01"]  # 仅取2016年以来的样本
close = df['close'].values
log_return = np.diff(np.log(close))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_acf(log_return, lags=20, ax=axes[0], title="收益率 ACF")
plot_acf(log_return**2, lags=20, ax=axes[1], title="平方收益率 ACF")
plt.tight_layout()
plt.show()
