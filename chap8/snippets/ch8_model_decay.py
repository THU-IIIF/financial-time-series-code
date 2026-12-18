# 第8章正文代码清单
class Cusum:
    def __init__(self, mean, std, b, a=0.5):
        self.mean, self.std, self.b, self.a = mean, std, b, a
        self.s = 0.0

    def update(self, ic):             # 每日收盘后调用一次
        z = (self.mean - ic) / self.std
        self.s = max(0.0, self.s + z - self.a)
        return self.s > self.b        # True表示报警
