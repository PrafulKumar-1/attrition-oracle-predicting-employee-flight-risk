import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# Generate synthetic employee data
data = {
    'Age': np.random.randint(22, 60, 100),
    'Department': np.random.choice(['Sales', 'Marketing', 'Engineering', 'HR'], 100),
    'DistanceFromHome': np.random.randint(1, 30, 100),
    'Education': np.random.choice([1, 2, 3, 4, 5], 100),
    'Gender': np.random.choice(['Male', 'Female'], 100),
    'JobSatisfaction': np.random.choice([1, 2, 3, 4], 100),
    'MonthlyIncome': np.random.randint(3000, 15000, 100),
    'NumCompaniesWorked': np.random.randint(0, 10, 100),
    'PercentSalaryHike': np.random.randint(11, 25, 100),
    'TotalWorkingYears': np.random.randint(1, 20, 100),
    'YearsAtCompany': np.random.randint(0, 10, 100),
    'Attrition': np.random.choice([0, 1], 100, p=[0.8, 0.2])  # 0: No, 1: Yes (Imbalanced)
}

df = pd.DataFrame(data)

# Convert categorical features to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['Department', 'Gender'])

# Separate features (X) and target (y)
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Example prediction for a new employee (using the mean of the training data for demonstration)
new_employee = pd.DataFrame({col: [X_train[col].mean()] for col in X_train.columns})
prediction = model.predict(new_employee)[0]

print(f"\nPredicted Attrition for New Employee: {prediction} (0: No, 1: Yes)")