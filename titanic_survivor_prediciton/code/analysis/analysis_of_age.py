import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn as sk
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
path=r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed.csv'

# 读取数据
df=pd.read_csv(path)

plt.figure(figsize=(10, 6))
sns.scatterplot(x='PassengerId', y='Age', hue='Survived', palette='viridis', data=df, alpha=0.5)
plt.xlabel('乘客ID')
plt.ylabel('年龄')
plt.show()

df_age_clean=df[df['Age'].notnull()]
df_age_nan=df[df['Age'].isnull()]

df_age_clean.to_csv(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_age_clean.csv',index=False)  # 保存新的CSV文件
df_age_nan.to_csv(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_age_nan.csv',index=False)  # 保存新的CSV文件

print('Over!')