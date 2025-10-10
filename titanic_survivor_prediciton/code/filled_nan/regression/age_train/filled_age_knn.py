# =======================
# kNN 预测 Titanic 乘客年龄
# =======================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False
# ---------------- 数据读取 ----------------
path = r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_age_clean.csv'
df = pd.read_csv(path)

# 只保留 Age 已知的行
df_age_known = df[df['Age'].notna()].copy()

# ---------------- 特征工程 ----------------
# 从 Name 中提取称谓 Title
df_age_known['Title'] = df_age_known['Name'].str.extract(r' ([A-Za-z]+)\.')

# 可用的特征
features = ['Pclass', 'Sex', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Title']
X = df_age_known[features]
y = df_age_known['Age']

# ---------------- 划分训练集与验证集 ----------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- 独热编码 ----------------
categorical_cols = ['Pclass', 'Sex', 'Embarked', 'Title']
numeric_cols = ['SibSp', 'Parch', 'Fare']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', 'passthrough', numeric_cols)
    ])

# ---------------- kNN 模型管道 ----------------
knn_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', KNeighborsRegressor(n_neighbors=5))
])

# ---------------- 训练与初步评估 ----------------
knn_model.fit(X_train, y_train)

y_train_pred = knn_model.predict(X_train)
y_val_pred = knn_model.predict(X_val)

print("初始模型 (k=5)")
print("训练集 MSE:", mean_squared_error(y_train, y_train_pred))
print("训练集 R² :", r2_score(y_train, y_train_pred))
print("验证集 MSE:", mean_squared_error(y_val, y_val_pred))
print("验证集 R² :", r2_score(y_val, y_val_pred))

# ---------------- 调整 k 并绘图 ----------------
k_values = range(1, 31)
train_r2 = []
val_r2 = []

for k in k_values:
    knn_model.set_params(model__n_neighbors=k)
    knn_model.fit(X_train, y_train)
    train_r2.append(r2_score(y_train, knn_model.predict(X_train)))
    val_r2.append(r2_score(y_val, knn_model.predict(X_val)))

# 绘制 k 与 R² 曲线
plt.figure(figsize=(8,5))
plt.plot(k_values, train_r2, label='训练集 R²', marker='o')
plt.plot(k_values, val_r2, label='验证集 R²', marker='s')
plt.xlabel('k (n_neighbors)')
plt.ylabel('R² Score')
plt.title('kNN 性能随 k 变化')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

best_k = k_values[np.argmax(val_r2)]
print(f"最佳 k = {best_k}, 验证集最高 R² = {max(val_r2):.4f}")

# ---------------- 使用最佳 k 重新训练并查看部分预测 ----------------
knn_model.set_params(model__n_neighbors=best_k)
knn_model.fit(X_train, y_train)
y_val_pred_best = knn_model.predict(X_val)

df_val_result = X_val.copy()
df_val_result['TrueAge'] = y_val
df_val_result['PredictedAge'] = y_val_pred_best
print("\n验证集前10条预测结果：")
print(df_val_result[['TrueAge','PredictedAge']].head(10))

import joblib

# 保存模型到文件
joblib.dump(knn_model, r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\knn_age_model.pkl')

print("✅ 模型已成功保存！")
