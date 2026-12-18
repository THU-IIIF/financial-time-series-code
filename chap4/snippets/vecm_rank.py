# 第4章正文代码清单
# result为coint_johansen的返回结果，result.eig为特征根lambda_hat
for r0 in range(3):
    lr_trace = -T * np.sum(np.log(1 - result.eig[r0:]))     # 对应正文中的迹统计量公式
    print(f"r0={r0}: 手动计算迹统计量={lr_trace:.3f}, 内置结果={result.lr1[r0]:.3f}")
