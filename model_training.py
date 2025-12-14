import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pickle

# Load dataset
df = pd.read_csv(
    "https://raw.githubusercontent.com/vishnupriya115/DiabetesRiskProject/refs/heads/main/diabetes.csv"
)

# ---------------------------
# EDA – Handling Missing Values
# ---------------------------
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'BMI', 'Insulin']
for col in cols_with_zeros:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].mean(), inplace=True)

# ---------------------------
# Duplicate Check
# ---------------------------
df.duplicated().sum()

# ---------------------------
# Outlier Visualization
# ---------------------------
for col in df.columns:
    if df[col].dtype != 'object':
        sns.boxplot(x=df[col])
        plt.show()

# ---------------------------
# Outlier Removal using IQR
# ---------------------------
out_list = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction']
for col in out_list:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    LB = Q1 - 1.5 * IQR
    UB = Q3 + 1.5 * IQR
    df = df[(df[col] >= LB) & (df[col] <= UB)]

# ---------------------------
# Train-Test Split
# ---------------------------
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Model Training
# ---------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# Save Model
# ---------------------------
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# ---------------------------
# Evaluation
# ---------------------------
y_pred = model.predict(X_test)
print("Confusion Matrix\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
