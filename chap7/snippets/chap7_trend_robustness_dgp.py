"""
用途：第 7 章波动率调整动量的稳健性例子。
设定：np.random.default_rng(7)；两段各 250 个交易日，真实趋势漂移相同
   mu=0.0006/天；低波动期日波动率 sigma1=1.0%，高波动期 sigma2=4.0%（4 倍）；
   动量窗口 L=20，波动率窗口 Lv=20，前瞻 h=20；M=logP[t]-logP[t-20]，
   Mstar=M/(20 日已实现波动率+1e-4)。
预期复现结果（实测）：
   低波动期（n=231）：std(原始动量 M)=0.04668，std(波动率调整动量 M*)=5.34535；
   高波动期（n=230）：std(M)=0.14464，std(M*)=4.12412。
   即原始动量标准差从 0.0467 增至 0.1446（约 3.1 倍），波动率调整动量
   仅从 5.345 变为 4.124（约 0.77 倍）。与本书  一致。
   附带：corr(M, 未来 20 日收益）低波动期 -0.0887、高波动期 0.1611；
   corr(M*, 未来 20 日收益）-0.0708 / 0.1796（本书中未引用，仅供参考）。
"""


import numpy as np
from scipy.stats import pearsonr

rng = np.random.default_rng(7)

n1, n2 = 250, 250  # regime lengths
mu = 0.0006         # daily true trend drift, same strength in both regimes
sigma1, sigma2 = 0.010, 0.040   # regime 1: low vol, regime 2: high vol (4x)

r1 = mu + sigma1 * rng.normal(size=n1)
r2 = mu + sigma2 * rng.normal(size=n2)
r = np.concatenate([r1, r2])
regime = np.array([1]*n1 + [2]*n2)

P = np.concatenate([[100.0], 100.0 * np.exp(np.cumsum(r))])
logP = np.log(P)

L, Lv, h = 20, 20, 20
eps = 1e-4

T = len(P)
M = np.full(T, np.nan)      # raw momentum
sigma_t = np.full(T, np.nan)
Mstar = np.full(T, np.nan)  # vol-adjusted momentum
fwd = np.full(T, np.nan)    # forward h-day realized return (for predictive check)

for t in range(max(L, Lv), T - h):
    M[t] = logP[t] - logP[t - L]
    window_ret = logP[t-Lv+1:t+1] - logP[t-Lv:t]
    sigma_t[t] = window_ret.std(ddof=1)
    Mstar[t] = M[t] / (sigma_t[t] + eps)
    fwd[t] = logP[t + h] - logP[t]

valid = ~np.isnan(M) & ~np.isnan(fwd)
reg_valid = regime[:len(valid)][:T-1] if False else None

# align regime label to same index space (regime has length T-1 originually from returns; rebuild per price-index)
regime_price = np.concatenate([[regime[0]], regime])  # length T, regime of the day's return realized into that price

for name, mask in [("regime1_lowvol", regime_price == 1), ("regime2_highvol", regime_price == 2)]:
    idx = mask & valid
    m_std = np.nanstd(M[idx])
    mstar_std = np.nanstd(Mstar[idx])
    c_raw, _ = pearsonr(M[idx], fwd[idx])
    c_adj, _ = pearsonr(Mstar[idx], fwd[idx])
    print(f"--- {name} (n={idx.sum()}) ---")
    print("std(raw momentum M) =", round(m_std, 5))
    print("std(vol-adj momentum M*) =", round(mstar_std, 5))
    print("corr(M, forward h-day return) =", round(c_raw, 4))
    print("corr(M*, forward h-day return) =", round(c_adj, 4))
    print()
