# 第7章正文代码清单
# idx: 每隔h日取一个样本（非重叠）
state = 10*np.sign(M60[idx]) + np.sign(basis[idx])
for s in np.unique(state):          # 四种联合状态
    print(s, y[idx][state == s].mean())
