# 第6章正文代码清单
text_signal = 5.0 * target * high_vol + noise1      # 仅高波动期有效
aux_signal  = 3.0 * target * trend    + noise2       # 仅趋势期有效
# 特征融合：所有模态原始特征直接拼接后训练同一个Ridge模型
X_M3 = concat([market_features, text_signal, text_signal*high_vol,
               aux_signal, aux_signal*trend])
# 预测融合：三个独立模型（各自单独调优正则化强度）等权组合
pred_fusion = (pred_market + pred_text + pred_aux) / 3
