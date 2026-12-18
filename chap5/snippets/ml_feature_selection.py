# 第5章正文代码清单
X_std = StandardScaler().fit_transform(X)
lasso = LassoCV(cv=5).fit(X_std, y)   # 交叉验证选择正则化参数lambda
n_selected = np.sum(np.abs(lasso.coef_) > 1e-4)
