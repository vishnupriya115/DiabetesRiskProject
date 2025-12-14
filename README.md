This project is a simple machine learning application that predicts whether a person is at risk of diabetes based on common health parameters. The goal of this project is to understand the end-to-end ML workflow — from data preprocessing and model training to deployment using a web interface.

📌 Project Overview
Diabetes is a chronic condition that requires early detection for effective management. In this project, a Random Forest Classifier is trained on a diabetes dataset to predict diabetes risk.
The trained model is then integrated with a Streamlit web application where users can enter health details and get instant predictions.

🛠️ Technologies Used
Python
Pandas & NumPy
Scikit-learn
Seaborn & Matplotlib
Streamlit
Pickle

📂 Project Structure
DiabetesRiskProject/
│── app.py                 # Streamlit application
│── model_training.py      # Data preprocessing & model training
│── diabetes.csv           # Dataset
│── requirements.txt       # Required libraries
│── README.md              # Project documentation

📊 Dataset
The dataset contains medical attributes such as:
Pregnancies
Glucose level
Blood pressure
Skin thickness
Insulin
BMI
Diabetes Pedigree Function
Age
The target variable is Outcome, which indicates whether a person is diabetic or not.

🔍 Data Preprocessing
The following steps were performed:
Replaced zero values with missing values for relevant features
Filled missing values using mean imputation
Checked and removed duplicate records
Detected and removed outliers using the IQR method
Split data into training and testing sets

🤖 Model Used
Random Forest Classifier
Trained with 100 estimators
Evaluated using:

Confusion Matrix
Classification Report (Precision, Recall, F1-Score)
