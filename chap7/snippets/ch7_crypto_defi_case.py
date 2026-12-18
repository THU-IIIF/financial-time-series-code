# 第7章正文代码清单
def rolling_forecast(x, y, make_model, cfg, h=1):
    bpd = cfg.bins_per_day
    win = cfg.train_days * bpd
    ok = np.isfinite(x).all(1) & np.isfinite(y)
    pred = np.full(len(y), np.nan)
    for s in range(win, len(y), bpd):       # 逐日重估
        tr = np.arange(s - win, s - h + 1)
        tr = tr[ok[tr]]                     # 标签须在s前实现
        te = np.arange(s, min(s + bpd, len(y)))
        te = te[np.isfinite(x[te]).all(1)]
        model = make_model()                # 每次重新实例化
        model.fit(x[tr], y[tr])
        pred[te] = model.predict(x[te])
    return pred
