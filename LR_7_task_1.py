
import pickle
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt

input_file = 'data_singlevar_regr.txt'

data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

print(f"Розмірність даних: {X.shape}")

num_training = int(0.8 * len(X))
num_test = len(X) - num_training

X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

print(f"Тренувальна вибірка: {X_train.shape[0]} samples")
print(f"Тестова вибірка: {X_test.shape[0]} samples")

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_test_pred = regressor.predict(X_test)

print("Коефіцієнти регресії:")
print(f"Коефіцієнт нахилу: {regressor.coef_[0]:.4f}")
print(f"Перетин: {regressor.intercept_:.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='green', label='Фактичні значення')
plt.plot(X_test, y_test_pred, color='black', linewidth=4, label='Прогнозовані значення')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Лінійна регресія - фактичні vs прогнозовані значення')
plt.legend()
plt.grid(True)
plt.show()

print("Linear regressor performance:")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("Median absolute error =", round(sm.median_absolute_error(y_test, y_test_pred), 2))
print("Explain variance score =", round(sm.explained_variance_score(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))

output_model_file = 'model.pkl'
with open(output_model_file, 'wb') as f:
    pickle.dump(regressor, f)
print(f"Модель збережена у файл: {output_model_file}")

with open(output_model_file, 'rb') as f:
    regressor_model = pickle.load(f)

y_test_pred_new = regressor_model.predict(X_test)
print("\nNew mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_new), 2))
