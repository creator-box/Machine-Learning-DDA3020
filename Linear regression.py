import numpy as np
from sklearn import linear_model


data_train = np.loadtxt('linear_regression_train.txt', delimiter=' ')
data_test = np.loadtxt('linear_regression_test.txt', delimiter=' ')
# Extract the first 11 elements from each row
x_train = data_train[:, :11]
y_train = data_train[:, -1]

reg = linear_model.LinearRegression()
reg.fit(x_train, y_train)
w = reg.coef_
predict = reg.predict(data_test)

w0 = reg.intercept_
coefficients = reg.coef_


print(f"The bias is (w0): {w0}")
print(f"The coefficients are as follow(w1, w2, ..., w11): {coefficients}")
print(f"The predictions is: {predict}")


x_train = np.hstack((np.ones((x_train.shape[0], 1)), x_train))

# the closed form solution
w_solve = np.linalg.inv(x_train.T @ x_train) @ x_train.T @ y_train
print()
w0 = w_solve[0]
coefficients = w_solve[1:]
data_test = np.hstack((np.ones((data_test.shape[0], 1)), data_test))
y = data_test @ w_solve

print(f"The bias is (w0): {w0}")
print(f"The coefficients are as follow(w1, w2, ..., w11): {coefficients}")
print(f"The predictions is: {y}")




