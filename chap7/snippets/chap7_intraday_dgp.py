"""
用途：第 7 章日内季节性演示（含夏令时切换、ACF 图、预测表与异常识别）。
   第 5 节为夏令时切换后季节因子偏差与 DST-aware 固定因子，
   在代码内以“# ---------- (5) ...”注释标明。
设定：np.random.default_rng(2024)；每日 48 个 30 分钟区间，300 天；
   前 100 天估计季节因子；第 200 天起夏令时（会话在 GMT 下提前 1 小时）；
   季节模式：东京/伦敦/纽约（与伦敦重叠）/13:30 美国数据发布/21-22 时低谷。
预期复现结果（实测）：
   季节因子估计 corr(S_rv_hat,true)=0.973，corr(S_v_hat,true)=0.996；
   S_rv 最高 2.32（13.75h）、最低 0.33（21.25h），比值 7.0；
   ACF raw 首值 0.714、adj 0.693（与本本书 坐标一致）；
   预测 R^2（第 101-199 天，切换前）：k=1 时 M0/M1/M2/M3 = 0.664/0.672/0.674/0.661；
   k=4 时 0.336/0.381/0.390/0.374；k=12 时 0.130/0.212/0.216/0.205。
   异常识别 top1%：原始分数 recall 0.133、precision 0.167、落在 12-16GMT 比例 0.417；
   季节调整后 recall 0.167、precision 0.208、落在重叠时段 0.167。
   夏令时切换（第 5 节追加）：第 199 天（切换前）固定因子 RMSE(log S)=0.065，
   滚动 0.234；切换后第 205/210/220/240 天固定因子均为 0.232，
   滚动分别为 0.197/0.213/0.163/0.175（即本书中 0.16-0.23）；
   按当地时间划分（固定因子平移 2 个区间）切换后 RMSE 仍为 0.065。
   与本书  一致。
"""


"""日内季节性：模拟24小时外汇30分钟数据（含夏令时切换），估计季节因子、ACF对比、
多步波动率预测与异常识别"""
import numpy as np

rng = np.random.default_rng(2024)
M, K = 48, 30                 # 每日48个30分钟区间（GMT 0-24时），每区间30个1分钟收益
D = 300
TR = 100                      # 前100天用于估计
SHIFT_DAY = 200               # 第200天起夏令时：各金融中心开收盘在GMT下提前1小时
h = (np.arange(M) + 0.5) * 24 / M


def bump(x, c, w):
    d = (x - c + 12) % 24 - 12
    return np.exp(-0.5 * (d / w) ** 2)


def pattern_rv(x):   # 东京、伦敦、纽约（与伦敦重叠）、13:30美国数据发布、21-22时流动性低谷
    s = (0.40 + 0.35 * bump(x, 2, 2.5) + 0.9 * bump(x, 8.5, 1.8) + 1.2 * bump(x, 14.5, 2.2)
         + 0.8 * bump(x, 13.6, 0.3) - 0.15 * bump(x, 21.5, 0.8))
    return s / s.mean()


def pattern_vol(x):  # 成交量：会话结构相同，但对数据发布的反应弱得多
    s = (0.3 + 0.4 * bump(x, 2, 2.5) + 1.0 * bump(x, 8.5, 2.0) + 1.1 * bump(x, 14.5, 2.4)
         + 0.1 * bump(x, 13.6, 0.3) - 0.2 * bump(x, 21.5, 0.8))
    return s / s.mean()


sRV = np.array([pattern_rv(h) if d < SHIFT_DAY else pattern_rv(h + 1) for d in range(D)])
sV = np.array([pattern_vol(h) if d < SHIFT_DAY else pattern_vol(h + 1) for d in range(D)])

log_sig_d = np.zeros(D)
for d in range(1, D):
    log_sig_d[d] = 0.9 * log_sig_d[d-1] + 0.25 * np.sqrt(1 - 0.81) * rng.normal()
g = np.zeros((D, M)); prev = 0.0
for d in range(D):
    for m in range(M):
        prev = 0.8 * prev + 0.3 * rng.normal(); g[d, m] = prev

vol_bin = np.exp(log_sig_d)[:, None] * np.sqrt(sRV) * np.exp(g)   # sRV为方差尺度的季节因子
base = 0.006 / np.sqrt(1440)
r1 = base * vol_bin[:, :, None] * rng.standard_t(6, size=(D, M, K)) / np.sqrt(1.5)
RV = (r1 ** 2).sum(axis=2)
Vol = np.exp(np.log(1000) + 0.5 * log_sig_d[:, None] + np.log(sV) + 0.4 * rng.normal(size=(D, M)))

# ---------- (1) 季节因子 ----------
S_rv_hat = RV[:TR].mean(0) / RV[:TR].mean()
S_v_hat = Vol[:TR].mean(0) / Vol[:TR].mean()
true_rv = sRV[0] * np.exp(2 * g).mean() ; true_rv = true_rv / true_rv.mean()
print('corr(S_rv_hat,true)=%.3f corr(S_v_hat,true)=%.3f corr(S_rv_hat,S_v_hat)=%.3f' % (
    np.corrcoef(S_rv_hat, sRV[0])[0, 1], np.corrcoef(S_v_hat, sV[0])[0, 1], np.corrcoef(S_rv_hat, S_v_hat)[0, 1]))
print('S_rv', S_rv_hat.round(2).tolist())
print('S_v ', S_v_hat.round(2).tolist())
i_max = S_rv_hat.argmax(); i_min = S_rv_hat.argmin()
print('S_rv max %.2f at %.2fh, min %.2f at %.2fh, ratio %.1f' % (S_rv_hat[i_max], h[i_max], S_rv_hat[i_min], h[i_min], S_rv_hat[i_max]/S_rv_hat[i_min]))
b = int(13.5 * 2)
print('bin 13:30-14:00: S_rv %.2f S_v %.2f' % (S_rv_hat[b], S_v_hat[b]))
print('Asia 0-7h mean S_rv %.2f S_v %.2f ; overlap 12-16h mean S_rv %.2f S_v %.2f' % (
    S_rv_hat[h < 7].mean(), S_v_hat[h < 7].mean(), S_rv_hat[(h >= 12) & (h < 16)].mean(), S_v_hat[(h >= 12) & (h < 16)].mean()))

# ---------- (2) ACF ----------
def acf(x, lags):
    x = x - x.mean(); v = (x * x).mean()
    return [float((x[:-k] * x[k:]).mean() / v) for k in lags]
raw = np.sqrt(RV[:TR]).ravel()
adj = (np.sqrt(RV[:TR]) / np.sqrt(S_rv_hat)[None, :]).ravel()
lags = [1, 6, 12, 24, 36, 48, 96]
print('lags', lags); print('ACF raw', np.round(acf(raw, lags), 3).tolist()); print('ACF adj', np.round(acf(adj, lags), 3).tolist())
pl = list(range(1, 97))
print('ACFPLOT raw', np.round(acf(raw, pl), 3).tolist())
print('ACFPLOT adj', np.round(acf(adj, pl), 3).tolist())

# ---------- (3) 多步对数实现方差预测 ----------
y = np.log(RV); flat = y.ravel(); T = len(flat); day = np.arange(T) // M
hr = np.tile(h, D)
S_fixed = np.tile(y[:TR].mean(0), (D, 1)).ravel()
S_roll = np.full((D, M), np.nan)
for d in range(20, D):
    S_roll[d] = y[d-20:d].mean(0)            # 仅使用d-20至d-1日，无前视
S_roll = S_roll.ravel()
S_zero = np.zeros(T)

def lagfeat(z):
    l0 = z
    ma6 = np.convolve(z, np.ones(6) / 6, 'full')[:T]
    ma48 = np.convolve(z, np.ones(48) / 48, 'full')[:T]
    return np.column_stack([np.ones(T), l0, ma6, ma48])

def run(k, S, fourier=False):
    """在t时刻（区间末）直接预测第t+k个区间的对数RV"""
    ya = flat - S if not np.all(np.isnan(S)) else flat
    X = lagfeat(ya)
    if fourier:
        ht = np.roll(hr, -k)                 # 目标区间的时刻在t时刻已知
        F = np.column_stack([f(2 * np.pi * j * ht / 24) for j in (1, 2, 3) for f in (np.sin, np.cos)])
        X = np.column_stack([X, F])
    tgt = np.r_[flat[k:], np.full(k, np.nan)]
    add = np.r_[S[k:], np.full(k, np.nan)]
    tgt_a = tgt - add
    ok = ~np.isnan(X).any(1) & ~np.isnan(tgt_a)
    tr = ok & (day >= 21) & (day < TR)
    beta = np.linalg.lstsq(X[tr], tgt_a[tr], rcond=None)[0]
    pred = X @ beta + add
    res = {}
    for nm, lo, hi in (('pre', TR, SHIFT_DAY), ('post', SHIFT_DAY + 1, D - 1)):
        mk = ok & (day >= lo) & (day < hi)
        res[nm] = np.mean((tgt[mk] - pred[mk]) ** 2)
        res[nm + '_var'] = np.var(tgt[mk])
    return res

print('k  | M0 none | M1 Fourier | M2 fixed-adj | M3 roll-adj   (OOS R2, pre-shift / post-shift)')
for k in (1, 4, 12):
    rows = [run(k, S_zero), run(k, S_zero, True), run(k, S_fixed), run(k, S_roll)]
    txt = ' | '.join('%.3f/%.3f' % (1 - r['pre'] / r['pre_var'], 1 - r['post'] / r['post_var']) for r in rows)
    print(k, '|', txt)

# ---------- (4) 异常识别 ----------
rng2 = np.random.default_rng(7)
yt = y[TR:SHIFT_DAY].copy()
n_ev = 60
ev = rng2.choice(yt.size, n_ev, replace=False); ev_d, ev_m = np.unravel_index(ev, yt.shape)
yt[ev_d, ev_m] += np.log(4.0)                # 突发消息：该区间实现方差放大4倍
mu_m = y[:TR].mean(0); sd_m = y[:TR].std(0)
z_raw = (yt - y[:TR].mean()) / y[:TR].std()
z_adj = (yt - mu_m) / sd_m
is_ev = np.zeros_like(yt, dtype=bool); is_ev[ev_d, ev_m] = True
overlap = (h >= 12) & (h < 16)
for nm, z in (('raw', z_raw), ('adj', z_adj)):
    for q in (0.99, 0.97):
        flag = z > np.quantile(z, q)
        tp = (flag & is_ev).sum()
        print('%s top%d%%: recall %.3f precision %.3f  flags in 12-16GMT %.3f' % (
            nm, round((1 - q) * 100), tp / is_ev.sum(), tp / flag.sum(), flag[:, overlap].sum() / flag.sum()))
print('share of bins in 12-16GMT %.3f; events in overlap %.3f' % (overlap.mean(), overlap[ev_m].mean()))

# ---------- (5) 夏令时切换后季节因子的偏差 ----------
Sf = y[:TR].mean(0)
true_post = np.log(sRV[SHIFT_DAY]); true_pre = np.log(sRV[0])
def dev(est, true):
    e = est - est.mean(); t = true - true.mean()
    return np.sqrt(np.mean((e - t) ** 2))
Sroll = S_roll.reshape(D, M)
for dd in (SHIFT_DAY - 1, SHIFT_DAY + 5, SHIFT_DAY + 10, SHIFT_DAY + 20, SHIFT_DAY + 40):
    tru = true_pre if dd < SHIFT_DAY else true_post
    print('day %d: RMSE(log S) fixed %.3f rolling %.3f' % (dd, dev(Sf, tru), dev(Sroll[dd], tru)))
print('DST-aware fixed (shift by 2 bins) post-shift RMSE %.3f' % dev(np.roll(Sf, -2), true_post))