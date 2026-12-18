"""
用途：第 7 章基差与期限结构的增量信息检验。
   依赖 chap7_futures_case_dgp.py 的 simulate()（须以 futures_case.py 之名
   S_obs 现货观测价与 tau1 剩余期限。
   注意：文件内还留有旧组 M2a/M3a（与 M2/M3 完全相同，无害）。
设定：与期货案例完全相同的 20 个模拟市场、滚动训练设置与测试区间
   ；仅 Ridge；特征：basis=(F1-S)/S 及其 250 日
   滚动标准化 Zb 与 20 日变化；年化对数基差 ba=log(F1/S)/tau1 及其滚动标准化
   Zba 与 20 日变化 dba20；期限 Slope/Slope12/Slope23；交互 inter=M60*Zba。
   组：M1=[M5,M20,M60,Mstar20,MAC]；M2raw=M1+[basis,Zb,dbasis20]；
   M2=M1+[basis_ann,Zba,dba20]；MT=M1+[Slope,Slope12,Slope23]；
   M3=M2+[Slope,Slope12,Slope23]；M2i=M2+[inter]。
预期复现结果（实测，20 种子，Pool(2)）：
   各组平均 IC：M1 -0.0009；M2raw 0.0041；M2 0.0089；MT 0.0188；
   M3 0.0116；M2i 0.0113（M2a/M3a 与 M2/M3 相同）。
   配对 IC 差值（本书  的表）：
     M1+原始相对基差 vs M1：+0.0050（本书 +0.005，SE 0.006，12/20；
       diff 0.0051、se 0.0063、wins 12/20）；
     M2 vs M1：+0.0099，SE 0.0061，14/20（本书 +0.010，0.006，14/20）；
     M2 vs 原始相对基差：+0.0048（本书 +0.005，0.002，14/20；
       diff 0.0048、se 0.0018、wins 14/20）；
     MT vs M1：+0.0197（本书 +0.020，0.006，15/20；MT 平均 IC 0.0188，
       与期货案例 Ridge-f2 的 0.0188 完全相同，本书作 0.019）；
     M3 vs MT：-0.0072（本书 -0.007，0.005，6/20）；
     M2+交互项 vs M2：+0.0023，SE 0.0033，9/20（本书 +0.002，0.003，9/20）。
   相关性：年化基差与期限结构斜率 corr_ba_slope 0.956（本书中“高达 0.96”，
     指年化基差；原始相对基差与斜率的相关 corr_basis_slope 为 0.91）；
   交互回归 t 值均值（常数，动量，Zba，交互）=[0.91, 1.24, -0.99, 0.30]，
   |t_inter|>1.96 的市场 0/20。
   与本书  一致。
"""


"""基差与趋势的联合预测：复用期货实战一节的模拟市场（同一组随机种子）"""
import numpy as np, futures_case as fc
from multiprocessing import Pool

def feats(d):
    X, y, sig20, logP = fc.build_features(d)
    basis = (d['F1'] - d['S']) / d['S']                    # 相对基差
    n = len(basis); L = 250
    mu_b = np.full(n, np.nan); sd_b = np.full(n, np.nan)
    for t in range(L, n):
        w = basis[t-L+1:t+1]; mu_b[t] = w.mean(); sd_b[t] = w.std(ddof=1)
    X['basis'] = basis
    X['Zb'] = (basis - mu_b) / (sd_b + 1e-6)                 # 滚动标准化基差
    ba = np.log(d['F1'] / d['S']) / d['tau1']                # 年化对数基差
    mu_a = np.full(n, np.nan); sd_a = np.full(n, np.nan)
    for t in range(L, n):
        w = ba[t-L+1:t+1]; mu_a[t] = w.mean(); sd_a[t] = w.std(ddof=1)
    X['basis_ann'] = ba; X['Zba'] = (ba - mu_a) / (sd_a + 1e-6)
    X['dba20'] = np.r_[np.full(20, np.nan), ba[20:] - ba[:-20]]
    X['dbasis20'] = np.r_[np.full(20, np.nan), basis[20:] - basis[:-20]]
    X['term'] = X['Slope']
    X['inter'] = X['M60'] * X['Zba']
    return X, y, sig20

G = {'M1': ['M5','M20','M60','Mstar20','MAC'],
     'M2raw': ['M5','M20','M60','Mstar20','MAC','basis','Zb','dbasis20'],
     'M2': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20'],
     'MT': ['M5','M20','M60','Mstar20','MAC','Slope','Slope12','Slope23'],
     'M3': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20','Slope','Slope12','Slope23'],
     'M2i': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20','inter'],
     'M2a': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20'],
     'M3a': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20','Slope','Slope12','Slope23']}

def run(seed):
    d = fc.simulate(seed); X, y, sig20 = feats(d); n = len(y); H = fc.H
    test_idx = np.arange(fc.WARM + fc.W + H, n - H - 1)   # 与期货实战一节相同的测试区间
    out = {}
    for g, cols in G.items():
        M = np.column_stack([X[c] for c in cols]); p = np.full(n, np.nan)
        for j, t in enumerate(test_idx):
            if j % fc.RETRAIN == 0:
                tr = np.arange(t - H - fc.W, t - H + 1); tr = tr[~np.isnan(M[tr]).any(1)]
                m = fc.MODELS['Ridge'](); m.fit(M[tr], y[tr])
            p[t] = m.predict(M[t:t+1])[0]
        out[g] = np.corrcoef(p[test_idx], y[test_idx])[0, 1]
    ok = ~np.isnan(X['Zba']) & ~np.isnan(y) & ~np.isnan(X['M60'])
    out['corr_basis_slope'] = np.corrcoef(X['basis'][ok], X['Slope'][ok])[0, 1]
    out['corr_Zb_slope'] = np.corrcoef(X['Zb'][ok], X['Slope'][ok])[0, 1]
    out['corr_ba_slope'] = np.corrcoef(X['basis_ann'][ok], X['Slope'][ok])[0, 1]
    # 非重叠样本上的交互项回归 t 统计量
    idx = np.where(ok)[0][::H]
    m60 = (X['M60'][idx] - X['M60'][idx].mean()) / X['M60'][idx].std()
    zb = X['Zba'][idx]
    A = np.column_stack([np.ones(len(idx)), m60, zb, m60 * zb]); yy = y[idx]
    beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
    res = yy - A @ beta; s2 = res @ res / (len(yy) - 4)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    out['t'] = beta / se
    # 趋势×基差四状态：未来5日收益均值（全样本，非重叠）
    tr_sign = np.sign(X['M60'][idx]); b_sign = np.sign(X['basis'][idx])
    for a in (1, -1):
        for b in (1, -1):
            mk = (tr_sign == a) & (b_sign == b)
            out[f'state_{a}_{b}'] = (yy[mk].sum(), mk.sum())
    out['frac_basis_pos'] = np.mean(X['basis'][ok] > 0)
    return out

if __name__ == '__main__':
    with Pool(2) as pool: R = pool.map(run, range(20))
    S = len(R)
    for g in G:
        v = np.array([r[g] for r in R]); print(g, 'IC %.4f se %.4f' % (v.mean(), v.std(ddof=1)/np.sqrt(S)))
    for a, b in (('M2','M1'), ('M3','M2'), ('M3','M1'), ('M2i','M2')):
        dd = np.array([r[a]-r[b] for r in R])
        print(a, '-', b, 'diff %.4f se %.4f wins %d/%d' % (dd.mean(), dd.std(ddof=1)/np.sqrt(S), (dd>0).sum(), S))
    for k in ('corr_basis_slope', 'corr_Zb_slope', 'corr_ba_slope', 'frac_basis_pos'):
        v = np.array([r[k] for r in R]); print(k, v.mean().round(3), v.min().round(3), v.max().round(3))
    T = np.array([r['t'] for r in R])
    print('t-stats mean (const, mom, Zb, inter):', T.mean(0).round(2), ' |t_inter|>1.96 in', (np.abs(T[:,3])>1.96).sum(), '/', S,
          ' t_Zb<-1.96 in', (T[:,2] < -1.96).sum(), ' t_mom>1.96 in', (T[:,1] > 1.96).sum())
    for a in (1, -1):
        for b in (1, -1):
            s_ = sum(r[f'state_{a}_{b}'][0] for r in R); c_ = sum(r[f'state_{a}_{b}'][1] for r in R)
            per = np.array([r[f'state_{a}_{b}'][0]/max(r[f'state_{a}_{b}'][1],1) for r in R])
            print('trend', a, 'basis', b, 'mean5d %.5f n %d  se %.5f' % (s_/c_, c_, per.std(ddof=1)/np.sqrt(S)))
