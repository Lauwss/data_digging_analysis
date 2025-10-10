import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
path = r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_initial_clean.csv'
df = pd.read_csv(path)

# 1. 提取票号前缀
def get_prefix(ticket):
    parts = re.split(r'\s+', str(ticket))
    # 如果第一段包含字母就是前缀，否则返回 'NO_PREFIX'
    return parts[0] if not parts[0].isdigit() else 'NO_PREFIX'

df['TicketPrefix'] = df['Ticket'].apply(get_prefix)

# 2. 提取票号数值部分
def get_number(ticket):
    match = re.search(r'\d+', str(ticket))
    return int(match.group()) if match else np.nan

df['TicketNumber'] = df['Ticket'].apply(get_number)
# 2. 统计每个前缀的数量
prefix_counts = df['TicketPrefix'].value_counts()
number_prefix=prefix_counts.sum()
print("票号前缀：")
print(number_prefix)
print("不同票号前缀的数量：")
print(prefix_counts)
# 3. 将数量过小的前缀统一为 "Rare"
threshold = 15   # 你可以根据数据调整，比如小于10合并成Rare
rare_prefixes = prefix_counts[prefix_counts < threshold].index
df['TicketPrefix'] = df['TicketPrefix'].replace(rare_prefixes, 'Rare')

# 检查处理结果
print(df['TicketPrefix'].value_counts())
# 3. 按前缀查看生还率
prefix_survival = df.groupby('TicketPrefix')['Survived'].mean().sort_values(ascending=False)
print("\n不同票号前缀的生还率：")
print(prefix_survival)

plt.figure(figsize=(10,5))
sns.barplot(x=prefix_survival.index, y=prefix_survival.values, palette='viridis')
plt.xticks(rotation=45)
plt.ylabel('生还率')
plt.xlabel('票号前缀')
plt.title('不同票号前缀的生还率')
plt.tight_layout()
plt.show()

# 4. 按票号数值区间查看生还率
df = df.dropna(subset=['TicketNumber'])  # 删除没有数字票号的行
df['TicketBin'] = pd.qcut(df['TicketNumber'], q=10, duplicates='drop')  # 分位数分箱

bin_survival = df.groupby('TicketBin')['Survived'].mean()
print("\n不同票号数值区间的生还率：")
print(bin_survival)

plt.figure(figsize=(10,5))
bin_survival.plot(kind='bar', color='steelblue', edgecolor='black')
plt.ylabel('生还率')
plt.xlabel('票号数值区间')
plt.title('票号数值与生还率的关系')
plt.tight_layout()
plt.show()
df=df.drop(columns=['Ticket'])  # 删除票号数值列
df.to_csv(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_tik_processed.csv',index=False)  # 保存处理后的CSV文件