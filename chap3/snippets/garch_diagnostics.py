# 第3章正文代码清单
from statsmodels.stats.diagnostic import het_arch

# 拟合前：对原始残差做ARCH-LM检验（对应本书公式）
lm_stat, lm_p, _, _ = het_arch(eps, nlags=5)
print(f"拟合前 原始残差: LM统计量={lm_stat:.2f}, p值={lm_p:.4f}")

# 拟合GARCH(1,1)后：对标准化残差z_t再次检验，p值应明显上升（不再拒绝H0）
z = am.std_resid
lm_stat2, lm_p2, _, _ = het_arch(z, nlags=5)
print(f"拟合后 标准化残差: LM统计量={lm_stat2:.2f}, p值={lm_p2:.4f}")
