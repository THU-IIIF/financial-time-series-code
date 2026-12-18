# 第4章正文代码清单
import numpy as np

P = np.linalg.cholesky(Sigma_eps)  # 满足 P P' = Sigma_eps 的一个解
theta = np.pi / 6
Q = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])  # 任意正交矩阵
B_rotated = P @ Q
print(P @ P.T)              # 与下式完全相等
print(B_rotated @ B_rotated.T)  # 说明P和P@Q都是Sigma_eps的有效分解，仅凭数据无法区分
