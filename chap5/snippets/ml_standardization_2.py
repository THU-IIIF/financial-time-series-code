# 第5章正文代码清单
x_with_outlier[:5] = [50, -45, 60, -55, 48]   # 5个极端观测，其余为标准正态
mu, sigma = x_with_outlier.mean(), x_with_outlier.std()
z_normal = (x_with_outlier - mu) / sigma                       # 普通z-score标准化

med, iqr = np.median(x_with_outlier), np.subtract(*np.percentile(x_with_outlier, [75, 25]))
z_robust = (x_with_outlier - med) / iqr                        # 基于中位数/IQR的稳健标准化
