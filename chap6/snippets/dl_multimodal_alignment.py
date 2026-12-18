# 第6章正文代码清单
# 正确对齐：t_available = 公布日，公布之前该季度数字不可见
correct_feature[publish_day : next_publish_day] = quarterly_signal[q]

# 错误对齐：按季度结束日直接标注，提前publish_lag天泄漏尚未公布的信息
leaky_feature[quarter_end : next_quarter_end] = quarterly_signal[q]
