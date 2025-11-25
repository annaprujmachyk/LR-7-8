
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.4 * X**2 + X + 4 + np.random.randn(m, 1)

lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_linear = lin_reg.predict(X)

poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(X, y, color='blue', alpha=0.7, label='Дані')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Згенеровані дані')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.scatter(X, y, color='blue', alpha=0.7, label='Дані')
X_sorted = np.sort(X, axis=0)
y_linear_sorted = lin_reg.predict(X_sorted)
plt.plot(X_sorted, y_linear_sorted, 'r-', linewidth=2, label='Лінійна регресія')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Лінійна регресія')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
plt.scatter(X, y, color='blue', alpha=0.7, label='Дані')
X_poly_sorted = poly_features.transform(X_sorted)
y_poly_sorted = poly_reg.predict(X_poly_sorted)
plt.plot(X_sorted, y_poly_sorted, 'g-', linewidth=2, label='Поліноміальна регресія')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Поліноміальна регресія')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("=== МАТЕМАТИЧНІ РІВНЯНЯ ===")
print(f"Оригінальна модель: y = 0.4*X² + 1.0*X + 4.0 + гаусів шум")
print(f"Лінійна регресія: y = {lin_reg.coef_[0][0]:.4f}*X + {lin_reg.intercept_[0]:.4f}")
print(f"Поліноміальна регресія: y = {poly_reg.coef_[0][1]:.4f}*X² + {poly_reg.coef_[0][0]:.4f}*X + {poly_reg.intercept_[0]:.4f}")

mse_linear = mean_squared_error(y, y_pred_linear)
mse_poly = mean_squared_error(y, y_pred_poly)
mae_linear = mean_absolute_error(y, y_pred_linear)
mae_poly = mean_absolute_error(y, y_pred_poly)

print("\n=== ПОРІВНЯННЯ МОДЕЛЕЙ ===")
print("Метрика\\t\\tЛінійна\\t\\tПоліноміальна")
print(f"R² score\\t{r2_score(y, y_pred_linear):.4f}\\t\\t{r2_score(y, y_pred_poly):.4f}")
print(f"MSE\\t\\t{mse_linear:.4f}\\t\\t{mse_poly:.4f}")
print(f"MAE\\t\\t{mae_linear:.4f}\\t\\t{mae_poly:.4f}")
