# 第4章正文代码清单
h_hat = {m: arch_model(df[m], mean='Zero', vol='GARCH', p=1, q=1)
              .fit(disp='off').conditional_volatility**2
         for m in ['S', 'B', 'F']}
grangercausalitytests(pd.DataFrame({'B': h_hat['B'], 'S': h_hat['S']}), maxlag=2)
