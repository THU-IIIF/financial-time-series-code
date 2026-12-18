# 第4章正文代码清单
from statsmodels.tsa.api import VAR

model = VAR(df)  # df的列顺序为[M, R, S]，对应递归假设中的信息传递顺序
sel = model.select_order(maxlags=6)   # AIC/BIC/HQIC均选择滞后阶数1
res = model.fit(1)
print("模型是否稳定:", res.is_stable())      # True
print(res.sigma_u)   # 残差协方差矩阵，作为结构识别的输入
