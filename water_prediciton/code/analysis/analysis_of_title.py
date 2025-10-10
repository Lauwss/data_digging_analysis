import pandas as pd
import re

# 假设df是Titanic数据
path = r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train.csv'
df = pd.read_csv(path)

# ---------------- 提取 Title ----------------
def extract_title(name):
    match = re.search(r',\s*([^\.]+)\.', name)  # 匹配逗号和点之间的称谓
    if match:
        return match.group(1).strip()
    else:
        return 'Unknown'

df['Title'] = df['Name'].apply(extract_title)

# 查看不同称谓
print(df['Title'].value_counts())

# ---------------- 合并稀有称谓 ----------------
common_titles = ['Mr', 'Mrs', 'Miss', 'Master']
df['Title'] = df['Title'].apply(lambda x: x if x in common_titles else 'Rare')

print("\n合并后的称谓分布：")
print(df['Title'].value_counts())

# 保存数据以便后续建模
df.to_csv(r'c:\Users\20342\Desktop\data_digging_analysis\titanic_survivor_prediciton\data\titanic\train_with_title.csv', index=False)
