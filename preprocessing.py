import pandas as pd

# 1. Load the dataset
df = pd.read_csv('titanic.csv')

# 2. Handling Missing Values
#-------------------------------
# A. Drop 'Cabin' column due to too many missing values, 77% missing
df.drop(columns=['Cabin'], inplace=True)

# B. Fill missing 'Age' values with the median age
median_age = df['Age'].median()
df.fillna(median_age, inplace=True)

# C. Fill missing 'Embarked' with Mode
mode_embarked = df['Embarked'].mode()[0]
df['Embarked'].fillna(mode_embarked, inplace=True)

# 3. Feature Selection (Drop useless columns)
# Name, Ticket, PassengerId are unique identifiers, not useful for prediction
df.drop(columns=['Name', 'Ticket', 'PassengerId'], inplace=True)

# 4. Encoding Categorical Variables
#-------------------------------
# A. Sex: male=0, female=1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# B. Embarked: One Hot Encoding
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 5. Check Cleaned Data
print("--- Cleaned Data Info ---")
print(df.info())
print("\n--- Preview of Cleaned Data ---")
print(df.head())

# 6. Save to CSV
df.to_csv("titanic_cleaned.csv", index=False)
print("\n✅ Data preprocessing complete! Saved as 'titanic_cleaned.csv'")