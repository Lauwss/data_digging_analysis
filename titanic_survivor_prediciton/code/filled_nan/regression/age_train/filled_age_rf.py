import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文标签
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 读取数据 ----------------
path = r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_age_clean.csv'
df = pd.read_csv(path)

# 只使用 Age 已知的行
df_age_known = df[df['Age'].notna()]

# ---------------- 编码类别特征 ----------------
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
le_prefix = LabelEncoder()
le_bin = LabelEncoder()
le_title = LabelEncoder()
df_age_known['Title_encoded'] = le_title.fit_transform(df_age_known['Title'])
df_age_known['Sex_encoded'] = le_sex.fit_transform(df_age_known['Sex'].astype(str))
df_age_known['Embarked_encoded'] = le_embarked.fit_transform(df_age_known['Embarked'].astype(str))
df_age_known['TicketPrefix_encoded'] = le_prefix.fit_transform(df_age_known['TicketPrefix'].astype(str))
df_age_known['TicketBin_encoded'] = le_bin.fit_transform(df_age_known['TicketBin'].astype(str))

# ---------------- 特征与标签 ----------------
features = ['Pclass', 'Sex_encoded', 'SibSp', 'Parch', 'Fare',
            'Embarked_encoded', 'TicketPrefix_encoded', 'TicketBin_encoded', 'Title_encoded']
X = df_age_known[features]
y = df_age_known['Age']

# ---------------- 划分训练集和验证集 ----------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- 网格搜索参数 ----------------
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5]
}

rfr = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(
    estimator=rfr,
    param_grid=param_grid,
    cv=5,            # 5折交叉验证
    scoring='r2',    # 使用R²评价
    n_jobs=-1        # 并行计算
)

grid_search.fit(X_train, y_train)

print("最佳参数组合:", grid_search.best_params_)
print("训练集最佳R²:", grid_search.best_score_)

# ---------------- 用最佳参数训练最终模型 ----------------
rfr_best = grid_search.best_estimator_
y_train_pred = rfr_best.predict(X_train)
y_val_pred = rfr_best.predict(X_val)

train_r2 = r2_score(y_train, y_train_pred)
val_r2 = r2_score(y_val, y_val_pred)
train_mse = mean_squared_error(y_train, y_train_pred)
val_mse = mean_squared_error(y_val, y_val_pred)

print(f"\n训练集 MSE: {train_mse:.2f}, R²: {train_r2:.3f}")
print(f"验证集 MSE: {val_mse:.2f}, R²: {val_r2:.3f}")

# ---------------- 可视化预测结果 ----------------
df_val_result = X_val.copy()
df_val_result['TrueAge'] = y_val
df_val_result['PredictedAge'] = y_val_pred

plt.figure(figsize=(8,6))
plt.scatter(df_val_result['TrueAge'], df_val_result['PredictedAge'], alpha=0.6, color='teal')
plt.plot([0,80],[0,80], 'r--')  # 对角线
plt.xlabel('真实年龄')
plt.ylabel('预测年龄')
plt.title('随机森林预测年龄对比')
plt.grid(True)
plt.tight_layout()
plt.show()

print(df_val_result[['TrueAge','PredictedAge']].head(10))
import joblib

# 保存模型到文件
joblib.dump(rfr_best, r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\rf_age_model.pkl')

print("✅ 模型已成功保存！")
