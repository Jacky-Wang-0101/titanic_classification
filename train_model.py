import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
df = pd.read_csv('titanic_cleaned.csv')

# 2. Seperate Feature(X) and Target (Y)
X = df.drop('Survived', axis=1)
Y = df['Survived']

# 3. Split Data (80% Train, 20% Test)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size= 0.2, random_state=42)

# 4. Train model (Logistic Regression)
print("Training the model...")
# max_iter=1000 ensures the model has enough time to find best logic
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)
print("Model trained successfully")

# 5. Make prediction
Y_pred = model.predict(X_test)

# 6. Evaluate the Model
accuracy = accuracy_score(Y_test, Y_pred)
conf_matrix = confusion_matrix(Y_test,Y_pred)

print(f"\n--- Model Performance ---")
print(f"Accuracy: {accuracy:.4f} (Score: {accuracy*100:.2f}%)")

print("\n--- Confusion Matrix ---")
print(conf_matrix)
# [True Negative, False Positive]  
# [False Negative, True Positive]

print("\n--- Classification Report ---")
print(classification_report(Y_test, Y_pred))

# 7. Visualize Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix (Actual vs Predicted)')
plt.xlabel('Predicted Label (0=Die, 1=Live)')
plt.ylabel('Actual Label (0=Die, 1=Live)')
plt.savefig('confusion_matrix.png')
print("Confusion Matrix plot saved as 'confusion_matrix.png'")