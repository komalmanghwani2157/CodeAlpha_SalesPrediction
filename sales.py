import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('Advertising.csv')

if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='Blues', fmt=".2f")
plt.title('Correlation between Advertising Channels and Sales')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.scatterplot(data=df, x='TV', y='Sales', ax=axes[0], color='blue')
axes[0].set_title('TV vs Sales')
sns.scatterplot(data=df, x='Radio', y='Sales', ax=axes[1], color='green')
axes[1].set_title('Radio vs Sales')
sns.scatterplot(data=df, x='Newspaper', y='Sales', ax=axes[2], color='red')
axes[2].set_title('Newspaper vs Sales')
plt.tight_layout()
plt.savefig('scatter_plots.png')
plt.close()

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_pred)

coefficients = pd.DataFrame({'Feature': X.columns, 'Coefficient': lr_model.coef_}).sort_values(by='Coefficient', ascending=False)

print("--- Data Info ---")
print(df.info())
print("\n--- Linear Regression Performance ---")
print(f"MSE: {lr_mse:.3f}")
print(f"RMSE: {lr_rmse:.3f}")
print(f"R-squared: {lr_r2:.3f}")
print("\n--- Model Coefficients ---")
print(coefficients)