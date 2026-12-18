"""基差与趋势的联合预测：复用期货实战一节的模拟市场（同一组随机种子）"""
import numpy as np
import ch7_futures_case_experiment as fc   # 复用期货实战一节的模拟器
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
     'M2i': ['M5','M20','M60','Mstar20','MAC','basis_ann','Zba','dba20','inter']}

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
    for a, b in (('M2raw','M1'), ('M2','M1'), ('MT','M1'), ('M3','M2'), ('M3','MT'), ('M3','M1'), ('M2i','M2'), ('M2','M2raw')):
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
