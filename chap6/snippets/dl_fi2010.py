# 第6章正文代码清单
p, r, f1, support = precision_recall_fscore_support(y_test, pred, labels=[0,1,2])
macro_f1 = f1.mean()   # 三个类别F1的算术平均
