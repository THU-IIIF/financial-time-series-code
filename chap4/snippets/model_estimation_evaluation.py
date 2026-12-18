# 第4章正文代码清单
train, test = df.iloc[:400], df.iloc[400:]
res = VAR(train).fit(1)

preds, history = [], train.copy()
for i in range(len(test)):
    fc = res.forecast(history.values[-1:], steps=1)
    preds.append(fc[0])
    history = pd.concat([history, test.iloc[i:i+1]])   # 滚动纳入新观测

mae = np.mean(np.abs(test.values - np.array(preds)), axis=0)
rmse = np.sqrt(np.mean((test.values - np.array(preds))**2, axis=0))
