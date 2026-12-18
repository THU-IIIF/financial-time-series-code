# 第4章正文代码清单
import numpy as np

Sigma_eps = np.array([[1.0, 0.3], [0.3, 1.0]])
P = np.linalg.cholesky(Sigma_eps)   # Sigma_eps = P P'
B0 = np.linalg.inv(P)               # B0 = P^{-1}，对应正文中B0^{-1}=P的情形
print(B0)
# 输出的B0恰好是下三角矩阵：B0[0,1]=0，即K(K-1)/2=1个约束
