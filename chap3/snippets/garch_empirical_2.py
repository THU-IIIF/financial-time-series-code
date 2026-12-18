# 第3章正文代码清单
from arch import arch_model

specs = {
    'GARCH':     dict(vol='GARCH',   p=1,        q=1),
    'EGARCH':    dict(vol='EGARCH',  p=1, o=1,    q=1),
    'GJR-GARCH': dict(vol='GARCH',   p=1, o=1,    q=1),  # o=1即引入非对称项
    'FIGARCH':   dict(vol='FIGARCH', p=1,         q=1),
}
results = {}
for name, spec in specs.items():
    am = arch_model(r, mean='Constant', dist='t', **spec)
    results[name] = am.fit(disp='off')
