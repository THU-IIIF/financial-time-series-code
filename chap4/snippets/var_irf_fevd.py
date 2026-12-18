# 第4章正文代码清单
res = VAR(df).fit(1)
irf = res.irf(15)                       # 计算未来15期的脉冲响应
resp_11 = irf.orth_irfs[:, 0, 0]        # Y1冲击 -> Y1的响应（对应Theta_h[0,0]）
resp_21 = irf.orth_irfs[:, 1, 0]        # Y1冲击 -> Y2的响应（对应Theta_h[1,0]）
