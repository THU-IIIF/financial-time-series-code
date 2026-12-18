# 第2章正文代码清单
from scipy.stats.mstats import winsorize
import numpy as np

# 对收益率序列做上下各 1% 的缩尾处理
returns = np.array([...])  # 原始收益率序列
returns_winsorized = winsorize(returns, limits=[0.01, 0.01])

# 缩尾后，WTI 事件当天的极端收益会被压缩到边界，
# 但不会像直接删除那样从数据集中彻底消失
