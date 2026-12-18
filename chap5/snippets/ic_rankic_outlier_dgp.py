# -*- coding: utf-8 -*-
"""
IC 与 RankIC 在极端收益下的稳健性（第 5 章“预测评价指标”节）

生成设定：N=100 只股票的横截面预测
    true_signal ~ N(0,1)；pred = 0.5*true_signal + N(0,1)；
    actual_return = true_signal + N(0,0.5)；
    加入 3 个极端收益：随机选 3 只股票，收益改为 ±U(8,12)；
    随机种子 11。
预期复现结果（本书  附近）：无极端值 IC=0.338、RankIC=0.302；
    有 3 个极端值后 IC=0.193（下降约 43%），RankIC=0.261（下降约 14%）。
验证环境：scipy 1.11.4：无极端值 IC=0.3377、RankIC=0.3016；
    有极端值 IC=0.1931、RankIC=0.2614，与本书中一致。
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr

np.random.seed(11)
N = 100  # 100只股票的横截面预测
true_signal = np.random.normal(0, 1, N)
pred = 0.5*true_signal + np.random.normal(0, 1, N)  # 预测值与真实信号有一定相关性
actual_return = true_signal + np.random.normal(0, 0.5, N)

# 加入少量极端收益(如财报暴雷、并购传闻等个股极端事件)
actual_with_outlier = actual_return.copy()
outlier_idx = np.random.choice(N, 3, replace=False)
actual_with_outlier[outlier_idx] = np.random.choice([-1, 1], 3) * np.random.uniform(8, 12, 3)

if __name__ == '__main__':
    ic_clean = pearsonr(pred, actual_return)[0]
    rankic_clean = spearmanr(pred, actual_return)[0]
    ic_outlier = pearsonr(pred, actual_with_outlier)[0]
    rankic_outlier = spearmanr(pred, actual_with_outlier)[0]

    print(f"无极端值: IC={ic_clean:.4f}, RankIC={rankic_clean:.4f}")
    print(f"有3个极端值: IC={ic_outlier:.4f}, RankIC={rankic_outlier:.4f}")
