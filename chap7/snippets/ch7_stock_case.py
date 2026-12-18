# 第7章正文代码清单
for t in range(TEST_START, T - 2):
    if (t - TEST_START) % RETRAIN_EVERY == 0:
        train = panel[(panel.t >= t - W) & (panel.t < t)]
        model.fit(train[feat_cols], train.target)
    pred = model.predict(panel[panel.t == t][feat_cols])
    actual = panel[panel.t == t].target          # 已实现的t+1期收益
