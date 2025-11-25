
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)

y_pred = regr.predict(X_test)

print("Коефіцієнти регресії:")
for i, coef in enumerate(regr.coef_):
    print(f"{diabetes.feature_names[i]}: {coef:.4f}")

print(f"Перетин: {regr.intercept_:.4f}")
print(f"R2 score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean absolute error: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"Mean squared error: {mean_squared_error(y_test, y_pred):.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_test, y_pred, edgecolors=(0, 0, 0), alpha=0.7)
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)
ax.set_xlabel('Виміряно')
ax.set_ylabel('Передбачено')
ax.set_title('Лінійна регресія - дані про діабет')
plt.grid(True)
plt.show()
