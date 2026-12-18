# 第8章正文代码清单
if state != 0:                    # 已持仓：检查退出条件
    if abs(zt) < cfg.z_close:
        reason = "回归"
    elif abs(zt) > cfg.z_stop:
        reason, locked = "止损", True
    elif held >= cfg.max_hold:
        reason, locked = "到期", True
    elif t == n - 1:
        reason = "期末"
new = 0.0 if reason else state
can_open = state == 0 and not locked
if can_open and cfg.z_open < abs(zt) < cfg.z_stop:
    new = -float(np.sign(zt))     # 空仓且偏离超过阈值
gross[t] = new * spread_ret[t]    # 仓位获得下一日收益
