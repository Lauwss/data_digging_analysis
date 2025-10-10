import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import joblib

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文标签
plt.rcParams['axes.unicode_minus'] = False

path=r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed.csv'

df=pd.read_csv(path)
df_age_nan = df[df['Age'].isna()]
from sklearn.preprocessing import LabelEncoder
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
rfr_best = joblib.load(r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\rf_age_model.pkl')

knn_model = joblib.load(r'c:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\knn_age_model.pkl')

meta_model = joblib.load(r'c:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\meta_model.pkl')

# ---------------- 5. 预测结果 ----------------
y_tree_pred = rfr_best.predict(X_tree)
y_knn_pred = knn_model.predict(X_knn)
y_meta_pred = meta_model.predict(np.c_[y_tree_pred, y_knn_pred])

df_test_result = df.copy()
df_test_result['TrueAge'] = y
df_test_result['PredictedAge'] = y_meta_pred

print(df_test_result[['PassengerId', 'TrueAge', 'PredictedAge']].head(10))

df_test_result.to_csv(r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed_age_filled.csv', index=False)