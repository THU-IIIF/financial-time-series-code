# 第4章正文代码清单
from statsmodels.tsa.api import VAR

model = VAR(df)
sel = model.select_order(maxlags=8)
print(sel.summary())
print("各准则选出的最优滞后阶数:")
print("AIC:", sel.aic, " BIC:", sel.bic, " HQIC:", sel.hqic, " FPE:", sel.fpe)
