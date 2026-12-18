# 第8章正文代码清单
def half_life(u):          # u: 窗口内的价差
    x, y = u[:-1], u[1:]
    phi = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    if not 0 < phi < 1:
        return np.inf      # 无回复或振荡
    return np.log(2) / -np.log(phi)
