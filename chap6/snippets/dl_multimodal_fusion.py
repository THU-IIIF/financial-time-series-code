# 第6章正文代码清单
# 情绪模态：仅在高波动状态(high_vol=1)下才与target相关，其余接近纯噪声
sentiment = beta * target * high_vol + noise

# 简单拼接：直接把情绪原始信号加入特征矩阵
X_concat = concat([price_features, sentiment])

# 门控/交互融合：额外加入"情绪 x 状态"的交互项，让模型能够区分
# 情绪信号在不同市场状态下的不同含义
X_gated = concat([price_features, sentiment, sentiment * high_vol])
