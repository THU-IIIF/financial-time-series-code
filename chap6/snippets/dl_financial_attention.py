# 第6章正文代码清单
median_vol = np.median(vol_feature)   # vol_feature为每个窗口最后一期的20日波动率
low_vol_idx = np.where(vol_feature <= median_vol)[0]
high_vol_idx = np.where(vol_feature > median_vol)[0]
avg_attn_low = A_all[low_vol_idx].mean(axis=0)     # 低波动状态下的平均注意力分布
avg_attn_high = A_all[high_vol_idx].mean(axis=0)   # 高波动状态下的平均注意力分布
