# 第8章正文代码清单
def fit(self, t):
    """t日收盘后训练：最后一个可用的特征日为 t - lag"""
    end = t - self.cfg.lag + 1          # lag = 2
    start = max(0, end - self.cfg.window)
    a = self.cxx[end] - self.cxx[start]
    a = a + self.cfg.ridge * np.eye(len(self.cols))
    b = self.cxy[end] - self.cxy[start]
    return np.linalg.solve(a, b)
