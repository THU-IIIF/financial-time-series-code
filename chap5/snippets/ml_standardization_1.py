# 第5章正文代码清单
mu_roll = pd.Series(x).rolling(W).mean()
sigma_roll = pd.Series(x).rolling(W).std()   # 随窗口移动不断更新，即z-score标准差的滚动版本
