
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import learning_curve

m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.4 * X**2 + X + 4 + np.random.randn(m, 1)
y = y.ravel()

train_sizes, train_scores, test_scores = learning_curve(
    LinearRegression(), X, y, cv=5, scoring='neg_mean_squared_error',
    train_sizes=np.linspace(0.1, 1.0, 10)
)

train_scores_mean = -train_scores.mean(axis=1)
test_scores_mean = -test_scores.mean(axis=1)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(train_sizes, train_scores_mean, 'o-', color='r', label='Тренувальна помилка')
plt.plot(train_sizes, test_scores_mean, 'o-', color='g', label='Тестова помилка')
plt.xlabel('Розмір тренувальної вибірки')
plt.ylabel('MSE')
plt.title('Криві навчання - Лінійна регресія')
plt.legend()
plt.grid(True)

poly_features_10 = PolynomialFeatures(degree=10, include_bias=False)
X_poly_10 = poly_features_10.fit_transform(X)

train_sizes_poly, train_scores_poly, test_scores_poly = learning_curve(
    LinearRegression(), X_poly_10, y, cv=5, scoring='neg_mean_squared_error',
    train_sizes=np.linspace(0.1, 1.0, 10)
)

train_scores_poly_mean = -train_scores_poly.mean(axis=1)
test_scores_poly_mean = -test_scores_poly.mean(axis=1)

plt.subplot(1, 3, 2)
plt.plot(train_sizes_poly, train_scores_poly_mean, 'o-', color='r', label='Тренувальна помилка')
plt.plot(train_sizes_poly, test_scores_poly_mean, 'o-', color='g', label='Тестова помилка')
plt.xlabel('Розмір тренувальної вибірки')
plt.ylabel('MSE')
plt.title('Криві навчання - Поліном ступеня 10')
plt.legend()
plt.grid(True)

poly_features_2 = PolynomialFeatures(degree=2, include_bias=False)
X_poly_2 = poly_features_2.fit_transform(X)

train_sizes_poly2, train_scores_poly2, test_scores_poly2 = learning_curve(
    LinearRegression(), X_poly_2, y, cv=5, scoring='neg_mean_squared_error',
    train_sizes=np.linspace(0.1, 1.0, 10)
)

train_scores_poly2_mean = -train_scores_poly2.mean(axis=1)
test_scores_poly2_mean = -test_scores_poly2.mean(axis=1)

plt.subplot(1, 3, 3)
plt.plot(train_sizes_poly2, train_scores_poly2_mean, 'o-', color='r', label='Тренувальна помилка')
plt.plot(train_sizes_poly2, test_scores_poly2_mean, 'o-', color='g', label='Тестова помилка')
plt.xlabel('Розмір тренувальної вибірки')
plt.ylabel('MSE')
plt.title('Криві навчання - Поліном ступеня 2')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("=== АНАЛІЗ КРИВИХ НАВЧАННЯ ===")
print("\n1. Лінійна регресія:")
print("   - Високі значення помилок (недонавчання)")
print("   - Криві близько одна до одної")
print("   - Модель занадто проста для даних")

print("\n2. Поліном ступеня 10:")
print("   - Низька тренувальна помилка")
print("   - Великий розрив між кривими (перенавчання)")
print("   - Модель занадто складна")

print("\n3. Поліном ступеня 2:")
print("   - Найкращий баланс помилок")
print("   - Криві зближуються")
print("   - Оптимальна складність моделі")
