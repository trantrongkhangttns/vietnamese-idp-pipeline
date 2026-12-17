import pandas as pd

df = pd.read_csv('runs/detect/train-11/results.csv')
df.columns = [c.strip() for c in df.columns]
print("Columns:", df.columns.tolist())
print("\nLast 5 rows:")
print(df[['epoch', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']].tail())
best_row = df.loc[df['metrics/mAP50(B)'].idxmax()]
print("\nBest row by mAP50:")
print(best_row[['epoch', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']])
