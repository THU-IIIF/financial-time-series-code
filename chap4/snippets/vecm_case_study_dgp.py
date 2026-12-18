# 第4章 §4.3.5“金融市场长期均衡案例”的合成数据生成代码
# 生成的数据文件 vecm_case_data.csv 供 vecm_case_study_1.py（Johansen 检验）
# 与 vecm_case_study_2.py（VECM 估计）使用。
#
# 真实的数据生成机制（“已知的真相”，用于反向检验方法能否将其找回）：
#   长期关系：X1 = beta0 + beta * X2 + ECT，beta = 0.9，beta0 = 0.05
#   调整系数：alpha1 = -0.10（市场1显著调整），alpha2 = 0.02（市场2几乎不调整）
#   短期传导：delta11 = 0.08（市场2滞后一期的价格变化影响市场1）
#   随机种子：17；样本量 n = 1200（约5年日频数据）
#   共同冲击 N(0, 0.01)，同时进入两个市场（进入市场1时乘以 beta）；
#   市场2特质冲击 N(0, 0.007)，市场1特质冲击 N(0, 0.008)
#   初值：X1[0] = 4.0，X2[0] = (4.0 - 0.05) / 0.9
#
# 预期复现结果：
#   ADF：X1(水平) -2.217，X2(水平) -2.039，ΔX1 -7.078，ΔX2 -15.863
#   Johansen 迹检验：r=0 时 80.704（临界值 15.494），r<=1 时 5.144（临界值 3.841）
#   VECM：beta_hat = (1, -0.867)，alpha1_hat = -0.107 (t=-5.76)，
#         alpha2_hat = 0.029 (t=1.51)，delta11_hat = 0.103
import os

import numpy as np
import pandas as pd

np.random.seed(17)
n = 1200  # 约5年日频数据

beta_true, beta0_true = 0.9, 0.05          # 长期关系: X1 = beta0 + beta*X2 + ECT
alpha1_true, alpha2_true = -0.10, 0.02      # 市场1显著调整，市场2调整很弱
delta11_true = 0.08                          # 市场2滞后收益率对市场1有短期传导

X1 = np.zeros(n); X2 = np.zeros(n)
X1[0], X2[0] = 4.0, (4.0 - beta0_true) / beta_true
for t in range(1, n):
    ect_prev = X1[t-1] - beta0_true - beta_true*X2[t-1]
    common_shock = np.random.normal(0, 0.01)
    dX2 = alpha2_true*ect_prev + common_shock + np.random.normal(0, 0.007)
    dX1 = (alpha1_true*ect_prev + beta_true*common_shock
           + delta11_true*(X2[t-1]-X2[t-2] if t >= 2 else 0)
           + np.random.normal(0, 0.008))
    X1[t] = X1[t-1] + dX1
    X2[t] = X2[t-1] + dX2

df = pd.DataFrame({'X1': X1, 'X2': X2})
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'vecm_case_data.csv')
df.to_csv(out_path, index=False)
print(f"生成{n}期模拟数据 -> {out_path}")
print(df.describe())
