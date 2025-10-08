import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset 
try:
    df = pd.read_csv('Fertilizer Prediction.csv')
except FileNotFoundError:
    df = pd.read_csv('Fertilizer Prediction .csv')
    df.columns = df.columns.str.strip()


# Get the counts of each fertilizer
fertilizer_counts = df['Fertilizer Name'].value_counts()

print("Number of times each fertilizer appears in the dataset:")
print(fertilizer_counts)


plt.figure(figsize=(10, 6))
sns.barplot(x=fertilizer_counts.index, y=fertilizer_counts.values)
plt.title('Distribution of Fertilizer Types in the Dataset')
plt.xlabel('Fertilizer Name')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()