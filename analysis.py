import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the dataset
df = pd.read_csv("titanic.csv")

# 2. Check for Missing Values ("The dirty data check")
print("--- Missing Values Count ---")
# isnull() checks for NaN, sum() counts them
print(df.isnull().sum())

# Calculate the percentage of missing values
missing_percentage = df.isnull().sum() / len(df) * 100
print("\n--- Missing Values Percentage ---")
print(missing_percentage[missing_percentage > 0])


# 3. Analyze Survival Rate by Gender
# Use seaborn to visualize: 0 = died, 1 = survived
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Sex', hue='Survived')
plt.title('Survival Count by Gender')
plt.show()

# 4. Analyze Survival Rate by Class (Rich vs Poor)
# Pclass: 1 = Upper, 2 = Middle, 3 = Lower
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Pclass', hue='Survived')
plt.title('Survival Count by Passenger Class')
plt.show()

# 5. Check Distribution of Age
# Drop Nan values temporarily for visualization
plt.figure(figsize=(8,5))
sns.histplot(df['Age'].dropna(), kde=True, bins=30)
plt.title('Age Distribution of Passengers')
plt.show()