"""
用途：第 7 章高频活动统一预测框架。
   simulate() 含流动性交易 u、
   单笔信息含量 c（见文件内 simulate 定义；
   初版 HAR 为 0.8206/0.5677，与本书数字不符，已弃用）。
设定：30 分钟区间（M=48）、250 个交易日；信息到达强度 g（AR(1) 0.9 +
   1% 概率新闻跳升）、流动性交易 u、信息含量 c、平均单笔规模 q；
   成交笔数 N ~ Poisson(200*exp(0.8*info+u))；区间真实方差
   sig2 = 0.0006^2*exp(info+c) + 0.0001^2*N/200；
   RV = sig2 * chi2(30)/30；价差含 c、g、u。
   季节因子：过去 20 日滚动估计（不含当日）；训练前 150 天、检验后 100 天；
   预测步长 k=1（30 分钟）、k=4（2 小时）；GBDT max_depth=3, max_iter=150,
   learning_rate=0.05, min_samples_leaf=50。
预期复现结果（实测，10 个种子）：
   k=1：纯 HAR 0.7424；HAR+成交量 0.7435（+0.0012）；HAR+笔数、规模 0.7443（+0.0019）；
     HAR+笔数、规模、价差 0.7566（+0.0142）；GBDT 0.7504（+0.0080）。
   k=4：纯 HAR 0.4995；HAR+成交量 0.4997；HAR+笔数、规模 0.4994；
     HAR+笔数、规模、价差 0.5050（+0.0055）；GBDT 0.4962（-0.0033）。
   与本书  的表一致（0.742/0.744/0.744/0.757/0.750；
   0.500/0.500/0.499/0.505/0.496）。
注意：运行中有“Mean of empty slice”警告（next_hiA_loV 在某些种子为空），
   无害。
"""


"""高频波动与交易活动预测：信息到达驱动成交笔数、成交量、实现波动率与价差（混合分布假说），
比较HAR-RV与加入交易活动、价差变量的预测效果（多随机种子）"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

M, D = 48, 250                # 30分钟区间、250个交易日
h = (np.arange(M) + 0.5) * 0.5


def bump(x, c, w):
    d = (x - c + 12) % 24 - 12
    return np.exp(-0.5 * (d / w) ** 2)


season = np.log(0.4 + 0.35 * bump(h, 2, 2.5) + 0.9 * bump(h, 8.5, 1.8) + 1.2 * bump(h, 14.5, 2.2))
season -= season.mean()


def simulate(seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(D)
    for d in range(1, D):
        a[d] = 0.9 * a[d-1] + 0.3 * np.sqrt(1 - 0.81) * rng.normal()
    T = D * M
    g = np.zeros(T); q = np.zeros(T); u = np.zeros(T); c = np.zeros(T)
    for t in range(1, T):
        g[t] = 0.9 * g[t-1] + 0.25 * rng.normal()           # 信息到达强度的日内持续成分
        news = rng.random() < 0.01
        if news:                                             # 偶发新闻：信息强度跳升后逐步衰减
            g[t] += rng.uniform(0.8, 1.5)
        u[t] = 0.9 * u[t-1] + 0.25 * rng.normal()           # 与信息无关的流动性交易
        c[t] = 0.95 * c[t-1] + 0.12 * rng.normal() + (0.5 if news else 0.0)   # 单笔交易的信息含量
        q[t] = 0.95 * q[t-1] + 0.15 * rng.normal()           # 平均单笔规模：与信息无关的机构交易成分
    info = np.repeat(a, M) + np.tile(season, D) + g
    N = rng.poisson(200 * np.exp(0.8 * info + u))            # 成交笔数 = 信息交易 + 流动性交易
    size = np.exp(q + 0.2 * rng.normal(size=T))               # 平均单笔规模
    V = N * size                                              # 成交量 = 笔数 × 平均规模
    sig2 = (0.0006) ** 2 * np.exp(info + c) + (0.0001) ** 2 * N / 200   # 区间真实方差：信息驱动 + 买卖反弹噪声
    RV = sig2 * rng.chisquare(30, T) / 30                     # 由30个1分钟收益计算的实现方差
    spread = np.exp(np.log(1e-4) + 0.4 * (c + 0.5 * g) - 0.3 * u + 0.15 * rng.normal(size=T))
    dur = 1800.0 / np.maximum(N, 1)                           # 平均持续期（秒）
    return dict(N=N, size=size, V=V, RV=RV, spread=spread, dur=dur)


def features(x):
    T = len(x['RV']); day = np.arange(T) // M; pos = np.arange(T) % M
    lrv = np.log(x['RV']); lN = np.log(np.maximum(x['N'], 1)); lV = np.log(x['V'] + 1)
    lS = np.log(x['size']); lsp = np.log(x['spread'])
    # 滚动日内季节因子（前20日，同一位置均值，无前视）
    def seas_adj(z):
        Z = z.reshape(D, M); S = np.full((D, M), np.nan)
        for d in range(20, D):
            S[d] = Z[d-20:d].mean(0)
        return (Z - S).ravel(), S.ravel()
    arv, Srv = seas_adj(lrv); aN, _ = seas_adj(lN); aV, _ = seas_adj(lV); asp, _ = seas_adj(lsp)
    def ma(z, k):
        c = np.convolve(np.nan_to_num(z), np.ones(k) / k, 'full')[:T]
        c[:k] = np.nan; return c
    F = dict(rv0=arv, rv6=ma(arv, 6), rv48=ma(arv, 48), lV=aV, lN=aN, lS=lS, lsp=asp)
    return F, lrv, Srv, day


SETS = {'M0 HAR': ['rv0', 'rv6', 'rv48'],
        'M1 +V': ['rv0', 'rv6', 'rv48', 'lV'],
        'M2 +N,Size': ['rv0', 'rv6', 'rv48', 'lN', 'lS'],
        'M3 +N,Size,Spread': ['rv0', 'rv6', 'rv48', 'lN', 'lS', 'lsp']}


def run(seed, k=1):
    x = simulate(seed); F, lrv, Srv, day = features(x); T = len(lrv)
    tgt = np.r_[lrv[k:], np.full(k, np.nan)]                 # t时刻预测第t+k个区间
    add = np.r_[Srv[k:], np.full(k, np.nan)]                  # 目标区间的季节基准（已知）
    out = {}
    TR = 150
    for name, cols in list(SETS.items()) + [('GBDT all', SETS['M3 +N,Size,Spread'])]:
        X = np.column_stack([np.ones(T)] + [F[c] for c in cols])
        ok = ~np.isnan(X).any(1) & ~np.isnan(tgt) & ~np.isnan(add)
        tr = ok & (day < TR); te = ok & (day >= TR)
        ya = tgt - add
        if name.startswith('GBDT'):
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                              min_samples_leaf=50, random_state=0).fit(X[tr], ya[tr])
            p = m.predict(X) + add
        else:
            b = np.linalg.lstsq(X[tr], ya[tr], rcond=None)[0]; p = X @ b + add
            if name == 'M3 +N,Size,Spread' and k == 1:
                out['coef'] = dict(zip(['c'] + cols, b.round(3)))
        e = tgt[te] - p[te]
        out[name] = 1 - np.mean(e ** 2) / np.var(tgt[te])
    # 同期关系：log RV 对 log N 与 log Size 回归（Jones-Kaul-Lipson式检验）
    Xc = np.column_stack([np.ones(T), np.log(np.maximum(x['N'], 1)), np.log(x['size'])])
    bc = np.linalg.lstsq(Xc, lrv, rcond=None)[0]
    out['contemp_bN'] = bc[1]; out['contemp_bS'] = bc[2]
    out['corr_lV_lrv'] = np.corrcoef(np.log(x['V'] + 1), lrv)[0, 1]
    out['corr_lN_lrv'] = np.corrcoef(np.log(np.maximum(x['N'], 1)), lrv)[0, 1]
    out['corr_ldur_lrv'] = np.corrcoef(np.log(x['dur']), lrv)[0, 1]
    out['corr_lsp_lrv'] = np.corrcoef(np.log(x['spread']), lrv)[0, 1]
    # 活跃度×波动状态（季节调整后，三分位）与下一区间调整后RV
    aN = F['lN']; arv = F['rv0']; nxt = np.r_[arv[1:], np.nan]
    ok = ~np.isnan(aN) & ~np.isnan(arv) & ~np.isnan(nxt)
    qa = np.quantile(aN[ok], [1/3, 2/3]); qv = np.quantile(arv[ok], [1/3, 2/3])
    hiA = aN >= qa[1]; hiV = arv >= qv[1]; loV = arv < qv[0]
    out['next_hiA_hiV'] = nxt[ok & hiA & hiV].mean(); out['next_hiA_loV'] = nxt[ok & hiA & loV].mean()
    out['share_hiA_loV'] = (ok & hiA & loV).sum() / (ok & hiA).sum()
    return out


if __name__ == '__main__':
    S = 10
    for k in (1, 4):
        R = [run(s, k) for s in range(S)]
        print('=== horizon k=%d (%.1fh) ===' % (k, k * 0.5))
        names = list(SETS) + ['GBDT all']
        for n in names:
            v = np.array([r[n] for r in R]); print('%-20s R2 %.4f (se %.4f)' % (n, v.mean(), v.std(ddof=1) / np.sqrt(S)))
        base = np.array([r['M0 HAR'] for r in R])
        for n in names[1:]:
            dlt = np.array([r[n] for r in R]) - base
            print('  %-18s - M0: %.4f se %.4f wins %d/%d' % (n, dlt.mean(), dlt.std(ddof=1) / np.sqrt(S), (dlt > 0).sum(), S))
        if k == 1:
            print('coef example (seed0):', R[0]['coef'])
            for key in ('contemp_bN', 'contemp_bS', 'corr_lV_lrv', 'corr_lN_lrv', 'corr_ldur_lrv', 'corr_lsp_lrv',
                        'next_hiA_hiV', 'next_hiA_loV', 'share_hiA_loV'):
                v = np.array([r[key] for r in R]); print('%s %.3f (sd %.3f)' % (key, v.mean(), v.std(ddof=1)))
