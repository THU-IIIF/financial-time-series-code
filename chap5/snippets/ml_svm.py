# 第5章正文代码清单
svm_linear = SVC(kernel='linear', C=1.0).fit(X_train, y_train)
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale').fit(X_train, y_train)
