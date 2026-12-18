# 第4章正文代码清单
from scipy.stats import chi2

LR = T * (np.log(np.linalg.det(Sigma_restricted)) - np.log(np.linalg.det(Sigma_unrestricted)))
df = 1  # 过度识别约束的个数
p_value = 1 - chi2.cdf(LR, df)
