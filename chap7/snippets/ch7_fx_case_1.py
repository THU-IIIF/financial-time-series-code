# 第7章正文代码清单
log = {k: np.log(v) for k, v in data.items()}
feats = {                                  # HAR：5分钟/30分钟/4小时/1天
    "rv": log["rv"],
    "rv6": trailing_mean(log["rv"], 6),
    "rv48": trailing_mean(log["rv"], 48),
    "rv288": trailing_mean(log["rv"], 288),
    "n": log["n"],                         # 笔数
    "size": log["volume"] - log["n"],      # 单笔规模
    "dn6": log["n"] - trailing_mean(log["n"], 6),
    "spread": log["spread"],
}
# 目标窗口的时刻在t时已知
target_hours = np.tile(HOURS, n_days)[(np.arange(T) + h) % T]
feats.update(time_features(target_hours))
