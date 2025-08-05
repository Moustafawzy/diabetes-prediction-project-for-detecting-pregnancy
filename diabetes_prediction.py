# --- Import Libraries ---
import pandas as pd 
import numpy  as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression 
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier 
from imblearn.over_sampling import RandomOverSampler 
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score 
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
plt.style.use('fivethirtyeight')

# --- Load and Explore Data ---
data = pd.read_csv('C:\\Users\\mustafawzy\\Downloads\\0000000000000 graduation edition project\\diabetes.csv')

print(data.head())
print(data.info())
print(data.describe())
print("Duplicated rows:", data.duplicated().sum())

# --- Correlation Heatmap ---
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(), annot=True, fmt='.2f', linewidths=0.5, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# --- Outcome Count Plot ---
sns.countplot(x='Outcome', data=data, palette=['g', 'r'])
plt.title('Diabetes Outcome Distribution')
plt.show()

# --- Box Plots and Distribution ---
plt.figure(figsize=(20, 6))

plt.subplot(1, 3, 1)
plt.title('Pregnancies Count')
sns.countplot(x='Pregnancies', data=data)

plt.subplot(1, 3, 2)
plt.title('Pregnancies Distribution')
sns.histplot(data['Pregnancies'], kde=True)

plt.subplot(1, 3, 3)
plt.title('Pregnancies Boxplot')
sns.boxplot(y=data['Pregnancies'])

plt.tight_layout()
plt.show()

# Boxplot for Age
sns.boxplot(data['Age'])
plt.title('Age Distribution')
plt.show()

# --- Feature Selection and Resampling ---
x = data.drop('Outcome', axis=1)
y = data['Outcome']

# Apply Random Oversampling to balance the data
rm = RandomOverSampler(random_state=41)
x_res, y_res = rm.fit_resample(x, y)

print('Original dataset class distribution:', Counter(y))
print('Resampled dataset class distribution:', Counter(y_res))

# --- Split Data ---
x_train, x_test, y_train, y_test = train_test_split(x_res, y_res, test_size=0.2, random_state=41)

# --- Models ---
model1 = LogisticRegression()
model2 = SVC()
model3 = RandomForestClassifier(n_estimators=100, class_weight='balanced')
model4 = GradientBoostingClassifier(n_estimators=1000)

columns = ['LogisticRegression', 'SVC', 'RandomForestClassifier', 'GradientBoostingClassifier']
result1 = []
result2 = []
result3 = []

# --- Evaluation Function ---
def cal(model):
    model.fit(x_train, y_train)
    pre = model.predict(x_test)
    accuracy = accuracy_score(pre, y_test)
    recall = recall_score(pre, y_test)
    f1 = f1_score(pre, y_test)

    result1.append(accuracy)
    result2.append(recall)
    result3.append(f1)

    sns.heatmap(confusion_matrix(pre, y_test), annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix: {model._class.name_}")
    plt.show()

    print(model)
    print(f'Accuracy: {accuracy:.2f}, Recall: {recall:.2f}, F1 Score: {f1:.2f}')  

# --- Train and Evaluate Models ---
for model in [model1, model2, model3, model4]:
    cal(model)

# --- Results ---
FinalResult = pd.DataFrame({
    'Algorithms': columns,
    'Accuracies': result1,
    'Recall': result2,
    'FScore': result3
})

print(FinalResult)

# --- Plot Metrics ---
fig, ax = plt.subplots(figsize=(20, 5))
plt.plot(FinalResult.Algorithms, FinalResult.Accuracies, label='Accuracy', marker='o')
plt.plot(FinalResult.Algorithms, FinalResult.Recall, label='Recall', marker='o')
plt.plot(FinalResult.Algorithms, FinalResult.FScore, label='F1 Score', marker='o')
plt.legend()
plt.title("Model Performance Metrics")
plt.grid(True)
plt.show()

# --- Predict New Patient ---
model3.fit(x_train, y_train)  # Ensure the model is trained

def predict_diabetes():
    print("\nEnter the following patient data to predict diabetes:")

    try:
        Pregnancies = int(input("Pregnancies: "))
        Glucose = float(input("Glucose: "))
        BloodPressure = float(input("BloodPressure: "))
        SkinThickness = float(input("SkinThickness: "))
        Insulin = float(input("Insulin: "))
        BMI = float(input("BMI: "))
        DiabetesPedigreeFunction = float(input("DiabetesPedigreeFunction: "))
        Age = int(input("Age: "))
    except ValueError:
        print("Invalid input. Please enter valid numeric values.")
        return

    patient_data = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                                  Insulin, BMI, DiabetesPedigreeFunction, Age]],
                                columns=x.columns)

    prediction = model3.predict(patient_data)[0]

    if prediction == 1:
        print("\n🛑 The model predicts that the patient HAS diabetes.")
    else:
        print("\n✅ The model predicts that the patient does NOT have diabetes.")

# --- Interactive Loop ---
while True:
    predict_diabetes()
    again = input("\nDo you want to test another patient? (yes/no): ").strip().lower()
    if again != 'yes':
        print("Exiting prediction mode. Stay healthy! 😎")
        break