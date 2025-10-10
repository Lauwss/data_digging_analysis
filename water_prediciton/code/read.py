import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
path=r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_with_title.csv'

feature=pd.read_csv(path)

print(feature.head())
print(feature.shape)

df=pd.DataFrame(feature)
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# 找出包含缺失值的行，并统计每行缺失值的数量
missing_counts = df.isna().sum(axis=0)            # 每行缺失值数量
missing_cols = missing_counts[missing_counts > 0] # 只保留有缺失值的行
df_age_nan=df[df['Age'].isna()] # 找出'Age'列中含缺失值的行
df_age_nan=df_age_nan.drop(columns=['Cabin']) 
df_embarked_nan=df[df['Embarked'].isna()] # 找出'Embarked'列中含缺失值的行
print(f"Embarked 列缺失值数量: {df_embarked_nan['Embarked']}")
print(f"Age 缺失行数: {len(df_age_nan)}")
print(df_age_nan['Age'].head())
print("\n含缺失值的行及对应缺失值数量：")
print(missing_cols)

df_new=df.drop(columns=['Cabin'])  # 删除'Cabin'列
df_new=df_new.dropna(subset=['Embarked'])  # 删除'Embarked'列中含缺失值的行
print(df_new.head())
print(df_new.shape)
df_new.to_csv(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_initial_clean.csv',index=False)  # 保存新的CSV文件
df_new_age=df_new['Age'].dropna()  
plt.figure(figsize=(10, 6))
plt.hist(df_new_age, bins='auto', edgecolor='black', color="navy",alpha=0.8)

plt.xlabel('年龄')
plt.ylabel('人数')
plt.title('年龄分布（区间自适应）')
plt.tight_layout()
plt.show()

