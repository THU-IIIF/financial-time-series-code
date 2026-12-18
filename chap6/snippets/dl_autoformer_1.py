# 第6章正文代码清单
trend_price = pd.Series(close).rolling(k).mean()      # 对应tau_t=MA_k(x_t)
season_price = close - trend_price                     # 对应rho_t=x_t-tau_t
trend_ret = pd.Series(log_ret).rolling(k).mean()
season_ret = log_ret - trend_ret
