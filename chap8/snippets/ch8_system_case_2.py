# 第8章正文代码清单
for d in range(first, last - 1):       # d：成交日
    s = d - 1                          # 信号日
    if s > first - 1 and (s - first + 1) % cfg.refit == 0:
        coef, version = model.fit(s), version + 1
    score = model.predict(data["x"][s], coef)
    target = target_weights(score, universe[s] & alive[d])
    held, turnover, cost = trade(held, target, tradable[d])
    gross = held @ ret[d + 1]
    log.append(...)                    # 当日全部记录
    held = drift(held, ret[d + 1])     # 持仓随价格漂移
