# 第6章正文代码清单
for k in [5, 10, 20]:
    labels = construct_three_class_labels(mid, k)     # 阈值取未来收益绝对值的样本中位数
    model = train_mini_deeplob(X_seq, labels, class_weighted=True)
    acc, macro_f1 = evaluate(model, X_test, y_test)
    majority_acc = np.bincount(y_test).max() / len(y_test)
