# 第7章正文代码清单
bounds = np.quantile(pred, np.linspace(0, 1, 6))     # 5分位边界
group = np.digitize(pred, bounds[1:-1])              # 按预测值分组
group_mean_return = [y[group == k].mean() for k in range(5)]
