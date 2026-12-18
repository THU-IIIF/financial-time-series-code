# 第3章正文代码清单
from arch import arch_model

am_norm = arch_model(r, mean='Zero', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
am_t    = arch_model(r, mean='Zero', vol='GARCH', p=1, q=1, dist='t').fit(disp='off')

print(f"正态分布: 对数似然={am_norm.loglikelihood:.2f}, AIC={am_norm.aic:.2f}")
print(f"Student-t: 对数似然={am_t.loglikelihood:.2f}, AIC={am_t.aic:.2f}, "
      f"估计自由度nu={am_t.params['nu']:.2f}")
# 若真实扰动具有厚尾特征，Student-t版本通常会给出更高的对数似然、更低的AIC
