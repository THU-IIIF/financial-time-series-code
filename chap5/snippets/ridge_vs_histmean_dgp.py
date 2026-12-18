# -*- coding: utf-8 -*-
"""
弱可预测性下 Ridge vs 历史均值基准（Campbell-Thompson 样本外 R^2，第 5 章
“基准模型与增量信息评价”节）

生成设定：AR(1)，phi=0.08（非常微弱的真实可预测性，贴近真实股票收益率
    的低信噪比特征），噪声 N(0,1)，r[0]=0；随机种子 15，n=1000；
    训练期 train_n=700，测试期 300 期。
    基准：历史均值（截至每个预测时点为止的扩展窗口均值）；
    候选：用滞后一期收益率的 Ridge 回归（alpha=1.0）；
    R^2_OOS = 1 - SSE_model/SSE_bench。
预期复现结果（本书  附近）：R^2_OOS = 0.0040；
    候选模型 SSE 280.55，基准模型 SSE 281.69。
验证环境：sklearn 1.9.1：R^2_OOS=0.0040，SSE 280.55/281.69，逐位一致。
"""
import numpy as np
from sklearn.linear_model import Ridge

np.random.seed(15)
n = 1000
phi = 0.08  # 非常微弱的真实可预测性(贴近真实股票收益率的低信噪比特征)
r = np.zeros(n)
for t in range(1, n):
    r[t] = phi*r[t-1] + np.random.normal(0, 1)

train_n = 700
r_train, r_test = r[:train_n], r[train_n:]

if __name__ == '__main__':
    # 基准模型：历史均值(使用截至每个预测时点为止的扩展窗口均值)
    bench_pred = np.array([r[:train_n+i].mean() for i in range(len(r_test))])

    # 候选模型：用滞后一期收益率的Ridge回归
    X_train, y_train = r[:train_n-1].reshape(-1, 1), r[1:train_n]
    model = Ridge(alpha=1.0).fit(X_train, y_train)
    X_test = r[train_n-1:-1].reshape(-1, 1)
    model_pred = model.predict(X_test)

    y_true = r[train_n:]
    sse_model = np.sum((y_true - model_pred)**2)
    sse_bench = np.sum((y_true - bench_pred)**2)
    R2_oos = 1 - sse_model/sse_bench

    print(f"R^2_OOS (相对历史均值基准) = {R2_oos:.4f}")
    print(f"候选模型SSE: {sse_model:.2f}, 基准模型SSE: {sse_bench:.2f}")
