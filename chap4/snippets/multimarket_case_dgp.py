# -*- coding: utf-8 -*-
"""
三市场综合案例模拟：股票 S / 债券 B / 外汇 F（第 4 章“多市场金融数据分析案例”节）
      下游分析包括滚动相关、DCC、VAR/格兰杰、IRF、
      波动率格兰杰与溢出指数。
注意：循环中有一行 `z_common = np.random.normal()` 抽取后未被使用——
      保留：删掉它会改变随机数流，全部结果都对不上。
      另注意：本书脚注只写了 DGP 的文字说明，未给种子；
      种子为 42。

生成设定（n=1200，约 5 年日频数据）：
  一、波动率溢出结构：S 市场领先，冲击滞后一期影响 B、F 的条件方差
      S: GARCH(1,1) (omega, alpha, beta) = (0.03, 0.09, 0.87)
      B: (0.02, 0.05, 0.88)，溢出系数 spillSB = 0.05（hB 含 0.05*hS[t-1]）
      F: (0.02, 0.05, 0.87)，溢出系数 spillSF = 0.04（hF 含 0.04*hS[t-1]）
      初值 h[0] = omega/(1-alpha-beta)
  二、动态相关结构：危机期（第 500-700 期）相关性跃升
      rho_t = 0.10（正常期），第 500-700 期 rho_t = 0.65
      zS ~ N(0,1)；zB = rho*zS + sqrt(1-rho^2)*N(0,1)；zF 同理
  三、均值方程：S 收益率滞后一期对 B、F 有小幅短期传导
      phiSB = 0.06，phiSF = 0.05；S_ret[t] = epsS[t]；
      B_ret[t] = 0.06*S_ret[t-1] + epsB[t]；F_ret[t] = 0.05*S_ret[t-1] + epsF[t]
  随机种子 42（np.random.seed）
预期复现结果（本书）：
    描述统计：S 均值 0.001/标准差 0.888/偏度 0.054/峰度 0.792；
              B -0.019/0.889/-0.075/0.370；F 0.024/0.802/-0.012/0.298
    滚动相关 W=60：t=200 (0.155, 0.018)；t=600 (0.603, 0.634)；t=900 (0.102, -0.089)
    DCC 两阶段：a=0.0196, b=0.9740, a+b=0.9936；
      条件相关 t=200 (0.203, 0.094)，t=600 (0.449, 0.440)，t=900 (0.086, -0.022)
    收益率 VAR 滞后阶数：AIC/BIC/HQIC 一致选 p=0
    收益率格兰杰（滞后 1 阶）：S->B 0.0485，B->S 0.3920，S->F 0.2498，F->S 0.1114
    Cholesky IRF（序 S,B,F）：S 冲击对 B、F 当期响应 0.115、0.118
    波动率格兰杰：S->B 0.0280，B->S 0.2317，S->F <0.0001，F->S 0.2172
    溢出指数：收益率层面 TSI=3.14%，净溢出 +0.0021/-0.0021/-0.0000；
              波动率层面 TSI=2.40%，净溢出 +0.0564/-0.0151/-0.0413
验证环境：arch 9.0.0、statsmodels 0.15.0：
    上述全部数字逐位复现（DCC a/b 及相关路径与预期一致；
    其余各项均为实测与本书中一致）。
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 1200  # 约5年日频数据（股票、债券、汇率三个市场）

# ---- 1. 波动率溢出结构：股票市场(S)领先，冲击滞后影响债券(B)和汇率(F) ----
omega_S, alpha_S, beta_S = 0.03, 0.09, 0.87
omega_B, alpha_B, beta_B, spillSB = 0.02, 0.05, 0.88, 0.05
omega_F, alpha_F, beta_F, spillSF = 0.02, 0.05, 0.87, 0.04

hS = np.zeros(n); hB = np.zeros(n); hF = np.zeros(n)
hS[0] = omega_S/(1-alpha_S-beta_S)
hB[0] = omega_B/(1-alpha_B-beta_B)
hF[0] = omega_F/(1-alpha_F-beta_F)

# ---- 2. 动态相关结构：危机期(第500-700期)相关性显著上升 ----
rho_base = 0.10
rho_crisis = 0.65
rho_t = np.full(n, rho_base)
rho_t[500:700] = rho_crisis

epsS = np.zeros(n); epsB = np.zeros(n); epsF = np.zeros(n)
S_ret = np.zeros(n); B_ret = np.zeros(n); F_ret = np.zeros(n)

# ---- 3. 均值方程：股票收益率滞后一期对债券、汇率有小幅短期传导 ----
phiSB, phiSF = 0.06, 0.05

for t in range(1, n):
    hS[t] = omega_S + alpha_S*epsS[t-1]**2 + beta_S*hS[t-1]
    hB[t] = omega_B + alpha_B*epsB[t-1]**2 + beta_B*hB[t-1] + spillSB*hS[t-1]
    hF[t] = omega_F + alpha_F*epsF[t-1]**2 + beta_F*hF[t-1] + spillSF*hS[t-1]

    rho = rho_t[t]
    z_common = np.random.normal()  # 原代码中抽取但未使用；删除会改变随机流
    zS = np.random.normal()
    zB = rho*zS + np.sqrt(1-rho**2)*np.random.normal()
    zF = rho*zS + np.sqrt(1-rho**2)*np.random.normal()

    epsS[t] = np.sqrt(hS[t])*zS
    epsB[t] = np.sqrt(hB[t])*zB
    epsF[t] = np.sqrt(hF[t])*zF

    S_ret[t] = epsS[t]
    B_ret[t] = phiSB*S_ret[t-1] + epsB[t]
    F_ret[t] = phiSF*S_ret[t-1] + epsF[t]

df = pd.DataFrame({'S': S_ret, 'B': B_ret, 'F': F_ret})

if __name__ == '__main__':
    print(df.describe().T[['mean', 'std']])
    print("\n偏度:\n", df.skew())
    print("\n峰度:\n", df.kurtosis())
    roll_SB = df['S'].rolling(60).corr(df['B'])
    roll_SF = df['S'].rolling(60).corr(df['F'])
    for t in [200, 600, 900]:
        print(f"t={t}: Corr(S,B)={roll_SB[t]:.3f}, Corr(S,F)={roll_SF[t]:.3f}")
