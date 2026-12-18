# 第2章正文代码清单
import numpy as np

np.random.seed(42)
n_survivors, n_delisted = 80, 20

# 存活股票：模拟长期正收益
survivor_returns = np.random.normal(0.08, 0.15, n_survivors)
# 退市股票：模拟退市前后的显著负收益
delisted_returns = np.random.normal(-0.45, 0.25, n_delisted)

survivorship_only = survivor_returns.mean()
full_sample = np.concatenate([survivor_returns, delisted_returns]).mean()

print(f"仅用存活样本估计的平均收益: {survivorship_only:.2%}")
print(f"包含退市股票的真实平均收益: {full_sample:.2%}")
print(f"幸存者偏差高估幅度: {survivorship_only - full_sample:.2%}")
