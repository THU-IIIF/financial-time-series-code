# 第7章正文代码清单
# 存量状态化：仅用过去90日计算滚动z值
reserve_z = rolling_z(log_reserve, 90)
# 流量方向化：方向性指标DI
di = (inflow - outflow) / (inflow + outflow + 1e-12)
