import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import LabelEncoder

plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文标签
plt.rcParams['axes.unicode_minus'] = False

path = r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed.csv'
df = pd.read_csv(path)

# ---------------- 2. 树模型特征编码 ----------------
le_title = LabelEncoder()
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
le_prefix = LabelEncoder()
le_bin = LabelEncoder()

# 对相应列进行标签编码
df['Title_encoded'] = le_title.fit_transform(df['Title'])
df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
df['Embarked_encoded'] = le_embarked.fit_transform(df['Embarked'])
df['TicketPrefix_encoded'] = le_prefix.fit_transform(df['TicketPrefix'])
df['TicketBin_encoded'] = le_bin.fit_transform(df['TicketBin'])

# 获取缺失Age值的行
df_age_nan = df[df['Age'].isna()]

# ---------------- 3. 树模型特征 ----------------
tree_features = ['Pclass', 'Sex_encoded', 'SibSp', 'Parch', 'Fare',
                 'Embarked_encoded', 'TicketPrefix_encoded', 'TicketBin_encoded', 'Title_encoded']

X_tree = df_age_nan[tree_features]

# ---------------- 4. KNN 特征 ----------------
cat_cols = ['Pclass', 'Sex', 'Embarked', 'TicketPrefix', 'TicketBin', 'Title']
num_cols = ['SibSp', 'Parch', 'Fare']

X_knn = df_age_nan[cat_cols + num_cols]

# ---------------- 5. 加载已训练模型 ----------------
rfr_best = joblib.load(r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\rf_age_model.pkl')
knn_model = joblib.load(r'c:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\knn_age_model.pkl')
meta_model = joblib.load(r'c:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\code\filled_nan\regression\age_train\meta_model.pkl')

# ---------------- 6. 预测结果 ----------------
y_tree_pred = rfr_best.predict(X_tree)  # 使用随机森林模型进行预测
y_knn_pred = knn_model.predict(X_knn)  # 使用KNN模型进行预测
y_meta_pred = meta_model.predict(np.c_[y_tree_pred, y_knn_pred])  # 使用元模型进行预测

# 填充预测结果
df.loc[df['Age'].isna(), 'Age'] = y_meta_pred  # 仅填充缺失值的Age列

# 输出填补后的结果
df_test_result = df.copy()

print(df_test_result[['PassengerId', 'Age']].head(10))  # 仅查看 'PassengerId' 和 'Age' 列
df_test_result =df_test_result.drop(columns=['Title_encoded', 'Sex_encoded', 'Embarked_encoded', 'TicketPrefix_encoded', 'TicketBin_encoded'])  # 删除填充后的列
negative_ages = df_test_result[df_test_result['Fare'] < 0]
print(negative_ages)  # 输出负值
# 保存到新文件
df_test_result.to_csv(r'C:\Users\Administrator\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed_age_filled.csv', index=False)
