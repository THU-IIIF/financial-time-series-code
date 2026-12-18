# 第4章“向量自回归模型：VAR”各小节共用的二元 VAR(1) 模拟数据生成代码
# 本 DGP（种子 5）生成正文所用的全部数值；各小节（稳定性/IRF/FEVD/排序/预测）
# 复用同一 DGP（种子、参数、初值均不变），仅下游分析不同。
# 注意与二元 VAR(2) 滞后阶数选择模拟（var2_lagselect_dgp.py）区分：
# 那是另一组模拟，与本 DGP 无关。
#
# 真实的数据生成机制（“已知的真相”，用于反向检验方法能否将其找回）：
#   Y_t = c + A1 @ Y_{t-1} + eps_t，t = 1, ..., n-1
#   A1 = [[0.5, 0.2], [0.3, 0.4]]；c = [0.01, -0.01]
#   eps_t ~ N(0, Sigma)，Sigma = [[1, 0.3], [0.3, 1]]（二元正态分布，同期相关 0.3）
#   随机种子：5（np.random.seed(5)，legacy RandomState）；样本量 n = 500
#   初值：Y[0] = (0, 0)（np.zeros((n, 2))，循环从 t=1 开始递推）
#   注意：正文设定句只写了 A1、Sigma（白噪声）、n=500，
#   未写分布（多元正态）、常数项 c、种子 5、初值 Y[0]=(0, 0)。
#
# 预期复现结果（statsmodels 0.15.0）：
#   VAR(1) 拟合：const = [-0.034874, -0.004912]，
#     A1_hat = [[0.470059, 0.242188], [0.300185, 0.443385]]
#   残差协方差 Sigma_hat：
#     [[1.009447, 0.311147], [0.311147, 0.970525]]，即正文的 [[1.009, 0.311], [0.311, 0.971]]
#   正交化 IRF：
#     Y1 冲击对 Y1：当期峰值 1.0047（正文 1.005）；
#     Y1 冲击对 Y2：滞后 1 期峰值 0.4389（正文 0.439），当期 0.3097（正文 0.310）
#   FEVD：
#     h=1 时 Y1 冲击贡献 Y2 预测误差方差 9.88%（正文 9.9%）；
#     h=10 时 32.69%（正文 32.7%）
#   长期乘子（取真实参数 A1 与 Sigma 的 Cholesky 分解 B0^{-1}=P）：
#     [Theta(1)]_12 = 0.7949
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

np.random.seed(5)
n = 500
A1_true = np.array([[0.5, 0.2], [0.3, 0.4]])
c_true = np.array([0.01, -0.01])
Sigma_true = np.array([[1, 0.3], [0.3, 1]])
Y = np.zeros((n, 2))
for t in range(1, n):
    eps = np.random.multivariate_normal([0, 0], Sigma_true)
    Y[t] = c_true + A1_true @ Y[t - 1] + eps

df = pd.DataFrame(Y, columns=['Y1', 'Y2'])

if __name__ == '__main__':
    res = VAR(df).fit(1)
    print('估计的 A1 矩阵 (res.coefs[0]):')
    print(res.coefs[0])
    print('\n常数项估计 (res.params.loc["const"]):')
    print(res.params.loc['const'].values)
    print('\n估计的残差协方差矩阵 Sigma_hat (res.sigma_u):')
    print(res.sigma_u.values)
    print('\n有效样本量 T_eff:', res.nobs)
    irf = res.irf(10)
    print('\nY1 冲击对 Y1 的正交化响应 (前 3 期):', irf.orth_irfs[:3, 0, 0])
    print('Y1 冲击对 Y2 的正交化响应 (前 3 期):', irf.orth_irfs[:3, 1, 0])
    fevd = res.fevd(10)
    print('\nY2 的 FEVD：h=1 时 Y1 冲击贡献 %.4f，h=10 时 %.4f'
          % (fevd.decomp[1][0, 0], fevd.decomp[1][9, 0]))
    # 长期乘子：用真实参数与 Sigma 的 Cholesky 分解
    P = np.linalg.cholesky(Sigma_true)
    Theta_1 = np.linalg.inv(np.eye(2) - A1_true) @ P
    print('\n[Theta(1)]_12（真实参数 + Cholesky B0^{-1}=P）: %.4f' % Theta_1[0, 1])
