# 第8章正文代码清单
def select_pairs(cfg, uni, start):
    # 只用形成期[start-formation, start)的数据
    pf = uni.log_price[start - cfg.formation:start]
    ...  # 回归得到beta、残差、检验统计量、半衰期、相关系数
    ok = table["half_life"].between(cfg.hl_min, cfg.hl_max)
    table = table[ok]
    if cfg.rank_by == "corr":   # 检验只作门槛
        table = table[table["df_t"] < cfg.df_gate]
        return table.nlargest(cfg.n_pairs, "corr")
    table = table.nlargest(cfg.prescreen, "corr")
    return table.nsmallest(cfg.n_pairs, "df_t")
