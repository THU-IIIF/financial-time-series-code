"""
用途：第 7 章期货案例（含稳健性小节）。
   其中 S_obs 现货观测价与 tau1 剩余期限是基差-趋势实验
   （chap7_basis_trend_dgp.py）所需的接口。
   注意：早期版本（T=2520 天约 10 年、W=750、旧 mu/y 过程、
   GBDT depth=3）跑 10 个种子得不到本书数字；本文件版本（见下）跑 20 个种子
   与本本书表一致。本文件设定要点：T_DAYS=3780（15 年）、W=1250（约 5 年）、
   mu[t]=0.998*mu[t-1]+0.0012*sqrt(1-0.998^2)*N、y[t]=0.995*y[t-1]+0.15*sqrt(1-0.995^2)*N、
   GBDT max_depth=2、learning_rate=0.03、min_samples_leaf=100、
   跳跃重新定义为纯换手价差 |diff(log(raw)) - r[1:]|（仅换手日）。
设定：20 个独立模拟品种（种子 0-19）；两状态 Markov 波动（切换概率 0.005/天，
   sigma 1.2%/2.5%）；mu 为 AR(1) 漂移（年化标准差约 30%）；便利收益 y 为 AR(1)
   （年化标准差 15%）；每 21 天到期、到期前 5 天换手；合约定价噪声 eta=0.0003*N；
   目标为未来 5 日对数收益；特征组 f1=[M5,M20,M60,Mstar20,MAC]，
   f2=f1+[Slope,Slope12,Slope23]，f3=f2+[dV,dOI,State]；
   Ridge 管道 StandardScaler+Ridge(alpha=10.0)；GBDT 见上；
   滚动：训练窗 W=1250，每 63 天重训；仓位 w=clip(kappa*pred/(sig20+1e-4),-1,1)，
   kappa=0.5/std(pred_train/(sig20+1e-4))；MA 规则基准 w=clip(0.5*sign(MAC)*sigbar/(sig20+1e-4),-1,1)；
   成本 0.05%/边（另算 0 与 0.10%）；换手日换仓成本按 |w_prev|+|w| 计。
预期复现结果（实测，20 种子，scikit-learn 1.7.2，约 206 秒）：
   MA 规则：DA 53.29%，IC 0.0526±0.0105，净 Sharpe 0.5115±0.1152，换手 0.0807。
   Ridge-f1：RMSE 0.0441，DA 52.29%，IC -0.0009，R2_OOS -0.0209，Sharpe 0.2382，换手 0.1615。
   Ridge-f2：RMSE 0.0441，DA 52.50%，IC 0.0188，R2 -0.0230，Sharpe 0.2819，换手 0.1480。
   Ridge-f3：RMSE 0.0442，DA 52.52%，IC 0.0200，R2 -0.0250，Sharpe 0.2673，换手 0.2144。
   GBDT-f1：RMSE 0.0443，DA 51.85%，IC -0.0049，R2 -0.0297，Sharpe 0.1007，换手 0.1914。
   GBDT-f2：RMSE 0.0442，DA 52.03%，IC 0.0151，R2 -0.0289，Sharpe 0.1924，换手 0.1685。
   GBDT-f3：RMSE 0.0442，DA 52.06%，IC 0.0156，R2 -0.0275，Sharpe 0.1814，换手 0.1918。
   与本书  逐数一致（本书中 IC/Sharpe 均取两位/三位小数）。
   稳健性：IC 增益 f2-f1 Ridge +0.0198±0.0062（15/20 改善）、GBDT +0.0201±0.0074（13/20）；
   净 Sharpe 增益 Ridge +0.0437±0.054（10/20）、GBDT +0.0917±0.0436（12/20）；
   成本 0/0.05%/0.10% 下规则 Sharpe 0.5858/0.5115/0.4370，Ridge-f3 0.4393/0.2673/0.0954；
   换手成本占比规则 58.23%、Ridge-f2 26.78%；纯换手跳跃平均 |.| 0.98%（日 |收益| 1.45%）；
   原始拼接 Ridge-f1 IC -0.0045（调整后 -0.0009，13/20 改善）；
   状态 IC：规则 0.0477/0.0650/0.0209，Ridge-f2 0.0412/0.0143/-0.0025；
   规则分状态净 Sharpe 0.6368/0.5861/0.2482。
注意：GBDT 的 IC 在 scikit-learn 1.9.1 下比 1.7.2 高约 0.0015
   （f2：0.0166 vs 1.7.2 的 0.0151；f3：0.0168 vs 0.0156；f1：-0.0042 vs -0.0049），
   均在标准误（约 0.012）之内；1.9.1 下运行时间也长得多（1851.9 秒 vs 1.7.2 的 205.6 秒）。
   股票案例的对照实验已证实这是 HistGradientBoosting 在 1.9.x 的实现变化：
   同一份股票案例代码在 scikit-learn 1.7.2 下 GBDT 与本本书表逐数一致，在 1.9.1 下显著偏离。
   因此本期货案例的 GBDT 小差异同样归因于版本差异；复现时建议使用 scikit-learn 1.7.x。
"""


"""期货趋势预测实战：模拟多合约商品期货 + 滚动训练 + 递进特征实验 + 多随机种子稳健性检验"""
import numpy as np
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

T_DAYS = 3780          # 约15年日频
BURN = 100
EXPIRY_GAP = 21        # 每月一个到期合约
ROLL_BEFORE = 5        # 到期前5个交易日换月
H = 5                  # 预测未来5日收益
W = 1250               # 滚动训练窗口约5年
RETRAIN = 63           # 每季度重新训练
WARM = 60
COST = 0.0005          # 单边交易成本 0.05%


def simulate(seed):
    rng = np.random.default_rng(seed)
    N = T_DAYS + BURN
    # 波动率状态（两状态马尔可夫）
    sig = np.empty(N); state = 0
    for t in range(N):
        if rng.random() < 0.005:
            state = 1 - state
        sig[t] = (0.012, 0.025)[state]
    # 缓慢变化的趋势漂移（时间序列动量来源）
    mu = np.zeros(N)
    for t in range(1, N):
        mu[t] = 0.998 * mu[t-1] + 0.0012 * np.sqrt(1 - 0.998**2) * rng.normal()
    # 年化便利收益（期限结构/持有收益来源）
    y = np.zeros(N)
    for t in range(1, N):
        y[t] = 0.995 * y[t-1] + 0.15 * np.sqrt(1 - 0.995**2) * rng.normal()
    eps = rng.normal(size=N)
    logS = np.cumsum(mu + sig * eps) + np.log(100)

    # 合约：每21日一个到期日
    n_contracts = N // EXPIRY_GAP + 6
    expiry = np.arange(1, n_contracts + 1) * EXPIRY_GAP
    eta = 0.0003 * rng.normal(size=(n_contracts, N))   # 合约定价噪声

    def logF(k, t):
        return logS[t] - y[t] * (expiry[k] - t) / 252.0 + eta[k, t]

    held = np.empty(N, dtype=int)
    for t in range(N):
        held[t] = np.searchsorted(expiry - t, ROLL_BEFORE, side='right')  # 首个剩余期限>5日的合约
    F1 = np.array([np.exp(logF(held[t], t)) for t in range(N)])
    F2 = np.array([np.exp(logF(held[t] + 1, t)) for t in range(N)])
    F3 = np.array([np.exp(logF(held[t] + 2, t)) for t in range(N)])
    # 持有收益：t时刻持有合约held[t]，在(t,t+1]上的对数收益
    r_hold = np.full(N, np.nan)
    for t in range(N - 1):
        r_hold[t + 1] = logF(held[t], t + 1) - logF(held[t], t)
    roll = np.zeros(N, dtype=bool); roll[1:] = held[1:] != held[:-1]
    raw_main = F1.copy()  # 未调整的直接拼接主力价格（含换月跳跃）

    # 市场活动：成交量与|收益|相关、持仓量随机游走，均不含方向信息
    logV = np.zeros(N); logOI = np.zeros(N)
    for t in range(1, N):
        logV[t] = 0.95 * logV[t-1] + 0.3 * abs(eps[t]) + 0.1 * rng.normal()
        logOI[t] = logOI[t-1] + 0.02 * rng.normal() - 0.05 * roll[t]
    V = np.exp(logV + 10); OI = np.exp(logOI + 11)

    S_obs = np.exp(logS + 0.002 * rng.normal(size=N))   # 现货报价（含报价噪声），最后抽取以不影响前述随机序列
    s = slice(BURN, N)
    return dict(r=r_hold[s], F1=F1[s], F2=F2[s], F3=F3[s], roll=roll[s],
                V=V[s], OI=OI[s], raw=raw_main[s], S=S_obs[s],
                tau1=((expiry[held] - np.arange(N)) / 252.0)[s])


def build_features(d, use_raw=False):
    r = np.nan_to_num(d['r'])
    n = len(r)
    logP = np.cumsum(r)  # 比例调整的分析型连续价格（对数）
    if use_raw:
        logP_feat = np.log(d['raw'])
    else:
        logP_feat = logP
    P = np.exp(logP_feat)
    X = {}
    for L in (5, 20, 60):
        X[f'M{L}'] = np.r_[np.full(L, np.nan), logP_feat[L:] - logP_feat[:-L]]
    rf = np.r_[np.nan, np.diff(logP_feat)]
    sig20 = np.full(n, np.nan)
    for t in range(20, n):
        sig20[t] = rf[t-19:t+1].std(ddof=1)
    X['Mstar20'] = X['M20'] / (sig20 + 1e-4)
    ma = lambda L: np.r_[np.full(L-1, np.nan), np.convolve(P, np.ones(L)/L, 'valid')]
    X['MAC'] = ma(20) / ma(60) - 1
    X['Slope'] = (d['F3'] - d['F1']) / d['F1']
    X['Slope12'] = (d['F2'] - d['F1']) / d['F1']
    X['Slope23'] = (d['F3'] - d['F2']) / d['F2']
    X['dV'] = np.r_[np.nan, np.diff(np.log(d['V'] + 1))]
    X['dOI'] = np.r_[np.nan, np.diff(np.log(d['OI'] + 1))]
    X['State'] = np.sign(rf) * np.sign(X['dOI'])
    target = np.r_[logP[H:] - logP[:-H], np.full(H, np.nan)]
    return X, target, sig20, logP


GROUPS = {
    'f1': ['M5', 'M20', 'M60', 'Mstar20', 'MAC'],
    'f2': ['M5', 'M20', 'M60', 'Mstar20', 'MAC', 'Slope', 'Slope12', 'Slope23'],
    'f3': ['M5', 'M20', 'M60', 'Mstar20', 'MAC', 'Slope', 'Slope12', 'Slope23', 'dV', 'dOI', 'State'],
}
MODELS = {
    'Ridge': lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    'GBDT': lambda: HistGradientBoostingRegressor(max_depth=2, max_iter=100, learning_rate=0.03,
                                                  min_samples_leaf=100, random_state=0),
}


def strategy(w, r_next, roll_next, sig, cost=COST):
    """w[t]: t日收盘后确定的仓位；r_next[t]: (t,t+1]持有收益；roll_next[t]: t日是否换月"""
    w_prev = np.r_[0.0, w[:-1]]
    tc = np.where(roll_next, np.abs(w_prev) + np.abs(w), np.abs(w - w_prev))
    roll_extra = np.where(roll_next, np.abs(w_prev) + np.abs(w) - np.abs(w - w_prev), 0.0)
    pnl = w * (np.exp(r_next) - 1) - cost * tc
    sharpe = pnl.mean() / pnl.std() * np.sqrt(252)
    wealth = np.cumprod(1 + pnl)
    mdd = np.max(1 - wealth / np.maximum.accumulate(wealth))
    ann = wealth[-1] ** (252 / len(pnl)) - 1
    return dict(sharpe=sharpe, ann=ann, mdd=mdd, turnover=tc.mean(),
                roll_cost_share=(cost * roll_extra).sum() / max((cost * tc).sum(), 1e-12))


def run_seed(seed, costs=(0.0, 0.0005, 0.001)):
    d = simulate(seed)
    X, y, sig20, logP = build_features(d)
    n = len(y)
    r_next = np.r_[d['r'][1:], np.nan]
    roll_t = d['roll']            # t日是否发生换月（t日收盘平旧开新）
    test_idx = np.arange(WARM + W + H, n - H - 1)
    out = {}
    regime_sig = sig20[test_idx]
    terc = np.quantile(regime_sig, [1/3, 2/3])
    regime = np.digitize(regime_sig, terc)   # 0低 1中 2高

    for mname, mk in MODELS.items():
        for g, cols in GROUPS.items():
            M = np.column_stack([X[c] for c in cols])
            preds = np.full(n, np.nan); bench = np.full(n, np.nan); kappa = None
            model = None
            for j, t in enumerate(test_idx):
                if j % RETRAIN == 0:
                    tr = np.arange(t - H - W, t - H + 1)      # 标签y[tau]需tau+H<=t，严格避免前视
                    tr = tr[~np.isnan(M[tr]).any(1) & ~np.isnan(y[tr])]
                    model = mk(); model.fit(M[tr], y[tr])
                    ins = model.predict(M[tr])
                    kappa = 0.5 / np.std(ins / (sig20[tr] + 1e-4))
                    mbar = y[tr].mean()
                preds[t] = model.predict(M[t:t+1])[0]
                bench[t] = mbar
            p = preds[test_idx]; yt = y[test_idx]; b = bench[test_idx]
            e = yt - p
            res = dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()),
                       DA=np.mean(np.sign(p) == np.sign(yt)),
                       IC=np.corrcoef(p, yt)[0, 1],
                       R2=1 - (e**2).sum() / ((yt - b)**2).sum())
            w = np.clip(kappa * p / (sig20[test_idx] + 1e-4), -1, 1)
            for c in costs:
                st = strategy(w, r_next[test_idx], roll_t[test_idx], sig20[test_idx], c)
                res[f'sharpe_c{c}'] = st['sharpe']
                if c == COST:
                    res.update(ann=st['ann'], mdd=st['mdd'], turnover=st['turnover'],
                               roll_share=st['roll_cost_share'])
            for k in range(3):
                mask = regime == k
                res[f'IC_reg{k}'] = np.corrcoef(p[mask], yt[mask])[0, 1]
                st = strategy(w[mask], r_next[test_idx][mask], roll_t[test_idx][mask], None)
                res[f'sharpe_reg{k}'] = st['sharpe']
            out[(mname, g)] = res

    # 规则型基准：sign(MA20-MA60)，波动率缩放
    mac = X['MAC'][test_idx]
    sigbar = np.nanmedian(sig20[test_idx[0] - W:test_idx[0]])
    w = np.clip(0.5 * np.sign(mac) * sigbar / (sig20[test_idx] + 1e-4), -1, 1)
    yt = y[test_idx]
    res = dict(DA=np.mean(np.sign(mac) == np.sign(yt)), IC=np.corrcoef(np.sign(mac), yt)[0, 1])
    for c in costs:
        st = strategy(w, r_next[test_idx], roll_t[test_idx], None, c)
        res[f'sharpe_c{c}'] = st['sharpe']
        if c == COST:
            res.update(ann=st['ann'], mdd=st['mdd'], turnover=st['turnover'], roll_share=st['roll_cost_share'])
    for k in range(3):
        mask = regime == k
        res[f'IC_reg{k}'] = np.corrcoef(np.sign(mac)[mask], yt[mask])[0, 1]
        res[f'sharpe_reg{k}'] = strategy(w[mask], r_next[test_idx][mask], roll_t[test_idx][mask], None)['sharpe']
    out[('Rule', 'MA')] = res

    # 数据陷阱：用未调整的直接拼接价格构造趋势特征（Ridge, f1）
    Xr, _, sigr, _ = build_features(d, use_raw=True)
    M = np.column_stack([Xr[c] for c in GROUPS['f1']])
    preds = np.full(n, np.nan)
    for j, t in enumerate(test_idx):
        if j % RETRAIN == 0:
            tr = np.arange(t - H - W, t - H + 1)
            tr = tr[~np.isnan(M[tr]).any(1) & ~np.isnan(y[tr])]
            model = MODELS['Ridge'](); model.fit(M[tr], y[tr])
        preds[t] = model.predict(M[t:t+1])[0]
    p = preds[test_idx]
    out[('Ridge', 'f1_raw')] = dict(IC=np.corrcoef(p, yt)[0, 1], DA=np.mean(np.sign(p) == np.sign(yt)))
    # 换月跳跃的规模
    jumps = np.abs(np.diff(np.log(d['raw'])) - d['r'][1:])[d['roll'][1:]]  # 纯换月价差（剔除当日真实收益）
    out['jump'] = dict(mean_abs_jump=jumps.mean(), mean_abs_daily=np.nanmean(np.abs(d['r'])),
                       n_test=len(test_idx))
    return out


if __name__ == '__main__':
    import time, pickle
    t0 = time.time()
    seeds = list(range(20))
    with Pool(2) as pool:
        results = pool.map(run_seed, seeds)
    pickle.dump(results, open('futures_case_results.pkl', 'wb'))
    print('elapsed', round(time.time() - t0, 1), 's')
