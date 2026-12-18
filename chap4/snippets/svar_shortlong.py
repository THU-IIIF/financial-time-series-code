# 第4章正文代码清单
Psi_1 = np.linalg.inv(np.eye(K) - A1)   # Psi(1) = (I - A1)^{-1}，对应正文中Theta(1)的VAR系数表达式
Theta_1 = Psi_1 @ B0_inv                # Theta(1) = Psi(1) @ B0^{-1}
print(Theta_1[0, 1])  # 检验"第2个结构冲击对Y1无长期影响"这一假设是否成立（是否为0）
