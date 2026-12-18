# -*- coding: utf-8 -*-
"""
危机期动态相关模拟：滚动窗口 / EWMA / DCC-GARCH（第 4 章“动态相关性与时变联动”
及“条件相关与DCC模型”两节）
      注意：mgarch 包第一阶段即报错失败（numpy 不兼容），
      随后改用下面的手动实现（arch 单变量 GARCH + scipy Nelder-Mead），
      本书中数字来自手动实现。运行本文件需要 arch 包（pip install arch）。

生成设定：
    X[t] = z1；Y[t] = rho_t*z1 + sqrt(1-rho_t^2)*z2；z1, z2 ~ N(0,1) 独立
    rho_t = 0.15（正常期），第 400-600 期（危机期）跃升至 0.75
    随机种子 9（np.random.seed），样本量 n=1000
滚动窗口 W=60；指数加权 lambda_EW=0.94（pandas ewm(alpha=1-0.94)，adjust=True 默认）
DCC 两阶段：第一阶段 arch_model(mean='Zero', GARCH(1,1)) 得标准化残差；
    第二阶段对 Q_t 递推做极大似然（Nelder-Mead，初值 a=0.03, b=0.90）。
预期复现结果：
    - 动态相关图：滚动窗口 47 个坐标、EWMA 49 个坐标全部逐位一致
      （如 t=300：滚动 0.230、EWMA 0.281；t=500：滚动 0.772、EWMA 0.769；
       t=800：滚动 -0.106、EWMA -0.051）
    - DCC：a_hat=0.0337, b_hat=0.9622, a+b=0.9958（本书中四舍五入为 0.034/0.962/0.996）
    - DCC 相关路径：t=100: 0.176, t=300: 0.240, t=500: 0.709, t=550: 0.754,
      t=700: 0.117, t=900: 0.124（本书中 t=550 记 0.754，t=100 约 0.18，t=900 约 0.12）
验证环境：arch 9.0.0、statsmodels 0.15.0：a=0.0337、b=0.9622 与预期完全一致；rho 路径 t=550 为 0.752，与本书中 0.754 相差 0.002，
    其余各点相差不超过 0.001——差异来自 arch 版本不同导致的第一阶段
    GARCH 拟合微小差别，不影响结论。
"""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize

np.random.seed(9)
n = 1000
true_corr = np.full(n, 0.15)
true_corr[400:600] = 0.75

X = np.zeros(n); Y = np.zeros(n)
for t in range(n):
    rho = true_corr[t]
    z1, z2 = np.random.normal(0, 1, 2)
    X[t] = z1
    Y[t] = rho*z1 + np.sqrt(1-rho**2)*z2

df = pd.DataFrame({'X': X, 'Y': Y})

if __name__ == '__main__':
    # 滚动窗口相关性 (W=60) 与指数加权相关性 (lambda=0.94)
    roll_corr = df['X'].rolling(60).corr(df['Y'])
    ewm_corr = df['X'].ewm(alpha=1-0.94).corr(df['Y'])
    for t in (300, 500, 800):
        print(f"t={t}: 滚动={roll_corr[t]:.3f}, EWMA={ewm_corr[t]:.3f}, 真实={true_corr[t]:.2f}")

    # 第一阶段：分别拟合单变量 GARCH(1,1)，得到标准化残差
    am_X = arch_model(X, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off')
    am_Y = arch_model(Y, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off')
    z = np.column_stack([am_X.std_resid, am_Y.std_resid])
    Qbar = np.cov(z.T)
    Qbar = Qbar / np.outer(np.sqrt(np.diag(Qbar)), np.sqrt(np.diag(Qbar)))

    # 第二阶段：DCC 对数似然，数值优化求解 a, b
    def dcc_negloglik(params):
        a, b = params
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        Q = Qbar.copy()
        ll = 0.0
        for t in range(1, n):
            zt1 = z[t-1:t, :]
            Q = (1-a-b)*Qbar + a*(zt1.T @ zt1) + b*Q
            Qstar_inv = np.diag(1/np.sqrt(np.diag(Q)))
            R = Qstar_inv @ Q @ Qstar_inv
            try:
                Rinv = np.linalg.inv(R)
            except np.linalg.LinAlgError:
                return 1e10
            zt = z[t, :]
            ll += -0.5*(np.log(np.linalg.det(R)) + zt @ Rinv @ zt - zt @ zt)
        return -ll

    res = minimize(dcc_negloglik, x0=[0.03, 0.90], method='Nelder-Mead')
    a_hat, b_hat = res.x
    print(f"估计得到 a={a_hat:.4f}, b={b_hat:.4f}, a+b={a_hat+b_hat:.4f}")

    # 用估计出的 a, b 计算 DCC 动态相关系数路径
    Q = Qbar.copy()
    rho_dcc = np.zeros(n)
    for t in range(1, n):
        Q = (1-a_hat-b_hat)*Qbar + a_hat*np.outer(z[t-1], z[t-1]) + b_hat*Q
        d = np.sqrt(np.diag(Q))
        R = Q/np.outer(d, d)
        rho_dcc[t] = R[0, 1]
    for t in [100, 300, 500, 550, 700, 900]:
        print(f"t={t}: DCC相关={rho_dcc[t]:.3f}, 真实={true_corr[t]:.2f}")
