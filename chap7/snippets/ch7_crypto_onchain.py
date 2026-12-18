# 第7章正文代码清单
nxt = lambda x: np.r_[x[1:], np.nan]            # 取t+1期的值
X_ok   = np.column_stack(market + [d_aa, nf, nf_7d, sf])
X_leak = np.column_stack(market + [d_aa, nxt(nf), nf_7d, sf])
oos_r2(X_ok, nxt(r)), oos_r2(X_leak, nxt(r))    # -0.008 vs 0.124
