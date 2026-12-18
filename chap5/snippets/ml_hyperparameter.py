# 第5章正文代码清单
depths, leafs = [2, 4, 8], [1, 10, 50]
grid_results = {(d,l): validate(max_depth=d, min_samples_leaf=l)
                for d in depths for l in leafs}   # 网格搜索：全部9组

candidates = [(random.choice(depths), random.choice(leafs)) for _ in range(5)]
random_results = {c: grid_results[c] for c in set(candidates)}  # 随机搜索：仅5次随机抽取
