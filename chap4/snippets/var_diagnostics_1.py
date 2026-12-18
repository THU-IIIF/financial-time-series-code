# 第4章正文代码清单
res = VAR(df).fit(1)
print("模型是否稳定:", res.is_stable())
print("伴随矩阵特征值:", np.linalg.eigvals(res.coefs[0]))  # 对VAR(1)，伴随矩阵即A_1
