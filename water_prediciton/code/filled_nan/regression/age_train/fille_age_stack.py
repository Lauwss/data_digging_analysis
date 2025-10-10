import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ---------------- 1. 读取数据 ----------------
path = r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_age_clean.csv'
df = pd.read_csv(path)

# ---------------- 2. 树模型特征编码 ----------------
le_title = LabelEncoder()
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
le_prefix = LabelEncoder()
le_bin = LabelEncoder()

df['Title_encoded']       = le_title.fit_transform(df['Title'])
df['Sex_encoded']         = le_sex.fit_transform(df['Sex'])
df['Embarked_encoded']    = le_embarked.fit_transform(df['Embarked'])
df['TicketPrefix_encoded']= le_prefix.fit_transform(df['TicketPrefix'])
df['TicketBin_encoded']   = le_bin.fit_transform(df['TicketBin'])

tree_features = ['Pclass', 'Sex_encoded', 'SibSp', 'Parch', 'Fare',
                 'Embarked_encoded', 'TicketPrefix_encoded', 'TicketBin_encoded', 'Title_encoded']

X_tree = df[tree_features]
y = df['Age']

# ---------------- 3. KNN 特征 ----------------
cat_cols = ['Pclass', 'Sex', 'Embarked', 'TicketPrefix', 'TicketBin', 'Title']
num_cols = ['SibSp', 'Parch', 'Fare']

X_knn = df[cat_cols + num_cols]

# ---------------- 4. 加载已训练模型 ----------------
rfr_best = joblib.load(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\rf_age_model.pkl')
xgb_best = joblib.load(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\xgb_age_model.pkl')
knn_model = joblib.load(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\knn_age_model.pkl')


# ---------------- 5. 基模型预测 ----------------
pred_rf  = rfr_best.predict(X_tree)
pred_xgb = xgb_best.predict(X_tree)
pred_knn = knn_model.predict(X_knn)

# ---------------- 7. 构建 stacking 特征 ----------------
X_meta = np.vstack([pred_rf, pred_knn]).T
y_meta = y

# ---------------- 8. 划分训练/验证集 ----------------
X_train_meta, X_val_meta, y_train_meta, y_val_meta = train_test_split(
    X_meta, y_meta, test_size=0.2, random_state=42
)

# ---------------- 9. 二级模型训练 (stacking) ----------------
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, r2_score, mean_squared_error

xgb_base = XGBRegressor(random_state=42)

param_grid = {
    'n_estimators': [5, 100, 200],
    'max_depth': [1, 4, 5],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.5, 0.8, 1.0],
    'colsample_bytree': [0.5, 0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    scoring=make_scorer(r2_score),
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train_meta, y_train_meta)

best_model = grid_search.best_estimator_

# 在验证集上预测
y_val_pred = best_model.predict(X_val_meta)
mse = mean_squared_error(y_val_meta, y_val_pred)
r2  = r2_score(y_val_meta, y_val_pred)

print("最佳参数组合:", grid_search.best_params_)
print("最佳交叉验证 R²:", grid_search.best_score_)
print(f"验证集表现: MSE={mse:.2f}, R²={r2:.3f}")
print("特征重要性:", best_model.feature_importances_)



