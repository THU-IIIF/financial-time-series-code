# 第8章正文代码清单
ic_full = corr(x, y)              # 错误：用到测试期标签
xt, yt = x[:n_train], y[:n_train]
ic_train = corr(xt, yt)           # 正确：只用训练期
keep = np.argsort(-np.abs(ic_train))[:10]
