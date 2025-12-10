import pandas as pd

# parquet 文件路径
path = r"./Datasets/Questions/novel_questions.parquet"

# 读取 parquet
df = pd.read_parquet(path)

# 统计 question_type 分布
counts = df["question_type"].value_counts()

print(counts)
