import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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

# ---------------- 6. 融合模型训练 ----------------
X_meta = np.vstack([pred_rf, pred_knn]).T
X_train_m, X_val_m, y_train_m, y_val_m = train_test_split(X_meta, y, test_size=0.2, random_state=42)

meta_model = LinearRegression()
meta_model.fit(X_train_m, y_train_m)


y_val_pred = meta_model.predict(X_val_m)
y_train_pred = meta_model.predict(X_train_m)
print(f"融合模型测试集：MSE={mean_squared_error(y_train_m, y_train_pred):.2f}, R²={r2_score(y_train_m, y_train_pred):.3f}")
print(f"融合模型验证集：MSE={mean_squared_error(y_val_m, y_val_pred):.2f}, R²={r2_score(y_val_m, y_val_pred):.3f}")
print("融合模型权重:", meta_model.coef_, " 截距:", meta_model.intercept_)
import joblib
joblib.dump(meta_model, r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\meta_model.pkl')
print("融合模型已保存。")