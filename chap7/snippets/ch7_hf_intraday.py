# 第7章正文代码清单
# RV: (D, M) 数组，行为交易日，列为日内区间
S_rv = RV[:100].mean(0) / RV[:100].mean()   # 季节因子，式(intraday-factor)
RV_adj = RV / S_rv                           # 逐区间除以季节因子
