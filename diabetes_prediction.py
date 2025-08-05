# --- Import Libraries ---
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression 
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier 
from imblearn.over_sampling import RandomOverSampler 
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score, precision_score
from sklearn.metrics import roc_curve, auc, precision_recall_curve, classification_report
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
plt.style.use('fivethirtyeight')

# Set style for better visualizations
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_palette("husl")

# --- Load and Explore Data ---
print("🔍 Loading and exploring diabetes dataset...")

# Try multiple possible dataset paths
dataset_paths = [
    'diabetes.csv',  # Current directory
    'data/diabetes.csv',  # Data subdirectory
    'C:\\Users\\mustafawzy\\Downloads\\0000000000000 graduation edition project\\diabetes.csv',  # Original path
]

data = None
for path in dataset_paths:
    try:
        data = pd.read_csv(path)
        print(f"✅ Dataset loaded successfully from: {path}")
        break
    except FileNotFoundError:
        continue

if data is None:
    print("❌ Dataset not found! Please ensure 'diabetes.csv' is in the project directory.")
    print("📥 You can download the dataset from:")
    print("   https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
    print("   or place it in the current directory as 'diabetes.csv'")
    exit(1)

print("\n📊 Dataset Overview:")
print(data.head())
print("\n📋 Dataset Information:")
print(data.info())
print("\n📈 Statistical Summary:")
print(data.describe())
print(f"\n🔍 Duplicated rows: {data.duplicated().sum()}")

# --- Enhanced Data Visualization Section ---
print("\n📊 Creating comprehensive visualizations...")

# 1. Correlation Heatmap with better styling
plt.figure(figsize=(12, 10))
correlation_matrix = data.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
            linewidths=0.5, cmap='coolwarm', center=0, square=True)
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Outcome Distribution with enhanced styling
plt.figure(figsize=(10, 6))
outcome_counts = data['Outcome'].value_counts()
colors = ['#2E8B57', '#DC143C']
plt.pie(outcome_counts.values, labels=['No Diabetes', 'Diabetes'], autopct='%1.1f%%', 
        colors=colors, startangle=90, explode=(0.05, 0.05))
plt.title('Diabetes Outcome Distribution', fontsize=16, fontweight='bold', pad=20)
plt.axis('equal')
plt.savefig('outcome_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Feature distributions by outcome
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

for i, feature in enumerate(features):
    row = i // 4
    col = i % 4
    
    # Create violin plot
    sns.violinplot(data=data, x='Outcome', y=feature, ax=axes[row, col], palette=['#2E8B57', '#DC143C'])
    axes[row, col].set_title(f'{feature} by Outcome', fontweight='bold')
    axes[row, col].set_xlabel('Outcome (0=No Diabetes, 1=Diabetes)')
    axes[row, col].set_ylabel(feature)

plt.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. Age distribution analysis
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.histplot(data=data, x='Age', hue='Outcome', multiple="stack", palette=['#2E8B57', '#DC143C'])
plt.title('Age Distribution by Outcome', fontweight='bold')

plt.subplot(1, 3, 2)
sns.boxplot(data=data, x='Outcome', y='Age', palette=['#2E8B57', '#DC143C'])
plt.title('Age Boxplot by Outcome', fontweight='bold')

plt.subplot(1, 3, 3)
age_bins = [20, 30, 40, 50, 60, 70, 80]
age_labels = ['20-29', '30-39', '40-49', '50-59', '60-69', '70+']
data['Age_Group'] = pd.cut(data['Age'], bins=age_bins, labels=age_labels, right=False)
age_outcome = pd.crosstab(data['Age_Group'], data['Outcome'])
age_outcome.plot(kind='bar', stacked=True, color=['#2E8B57', '#DC143C'])
plt.title('Age Groups vs Diabetes Outcome', fontweight='bold')
plt.xlabel('Age Group')
plt.ylabel('Count')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('age_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. Glucose and BMI relationship
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.scatterplot(data=data, x='Glucose', y='BMI', hue='Outcome', palette=['#2E8B57', '#DC143C'], alpha=0.7)
plt.title('Glucose vs BMI by Outcome', fontweight='bold')

plt.subplot(1, 2, 2)
sns.scatterplot(data=data, x='Age', y='Glucose', hue='Outcome', palette=['#2E8B57', '#DC143C'], alpha=0.7)
plt.title('Age vs Glucose by Outcome', fontweight='bold')

plt.tight_layout()
plt.savefig('glucose_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Feature Selection and Resampling ---
print("\n⚖️ Preparing data for modeling...")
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
models = {
    'Logistic Regression': LogisticRegression(random_state=41, max_iter=1000),
    'Support Vector Machine': SVC(random_state=41, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=41),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=41)
}

# --- Enhanced Evaluation Function ---
def evaluate_model(model, model_name, x_train, y_train, x_test, y_test):
    """Enhanced evaluation function with comprehensive metrics and visualizations"""
    
    # Train the model
    model.fit(x_train, y_train)
    
    # Make predictions
    y_pred = model.predict(x_test)
    y_pred_proba = model.predict_proba(x_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n📊 {model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Classification report
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    # Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title(f'Confusion Matrix - {model_name}', fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ROC Curve (if model supports probability)
    if y_pred_proba is not None:
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}', fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(f'roc_curve_{model_name.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Precision-Recall Curve
        plt.figure(figsize=(8, 6))
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall_curve, precision_curve)
        
        plt.plot(recall_curve, precision_curve, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}', fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.savefig(f'pr_curve_{model_name.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc if y_pred_proba is not None else None,
        'pr_auc': pr_auc if y_pred_proba is not None else None
    }

# --- Train and Evaluate All Models ---
print("\n🤖 Training and evaluating models...")
results = []

for model_name, model in models.items():
    result = evaluate_model(model, model_name, x_train, y_train, x_test, y_test)
    results.append(result)

# --- Comprehensive Results Comparison ---
results_df = pd.DataFrame(results)
print("\n📊 Model Performance Comparison:")
print(results_df.round(4))

# --- Enhanced Results Visualization ---
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Accuracy Comparison
axes[0, 0].bar(results_df['model_name'], results_df['accuracy'], color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
axes[0, 0].set_title('Model Accuracy Comparison', fontweight='bold')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].tick_params(axis='x', rotation=45)

# 2. Precision, Recall, F1 Comparison
x_pos = np.arange(len(results_df['model_name']))
width = 0.25

axes[0, 1].bar(x_pos - width, results_df['precision'], width, label='Precision', color='#FF6B6B')
axes[0, 1].bar(x_pos, results_df['recall'], width, label='Recall', color='#4ECDC4')
axes[0, 1].bar(x_pos + width, results_df['f1_score'], width, label='F1-Score', color='#45B7D1')
axes[0, 1].set_title('Precision, Recall, and F1-Score Comparison', fontweight='bold')
axes[0, 1].set_ylabel('Score')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(results_df['model_name'], rotation=45)
axes[0, 1].legend()

# 3. ROC AUC Comparison
axes[1, 0].bar(results_df['model_name'], results_df['roc_auc'], color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
axes[1, 0].set_title('ROC AUC Comparison', fontweight='bold')
axes[1, 0].set_ylabel('ROC AUC')
axes[1, 0].tick_params(axis='x', rotation=45)

# 4. PR AUC Comparison
axes[1, 1].bar(results_df['model_name'], results_df['pr_auc'], color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
axes[1, 1].set_title('Precision-Recall AUC Comparison', fontweight='bold')
axes[1, 1].set_ylabel('PR AUC')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Feature Importance Analysis (for tree-based models) ---
print("\n🔍 Analyzing feature importance...")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Random Forest Feature Importance
rf_model = models['Random Forest']
feature_importance_rf = pd.DataFrame({
    'feature': x.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

sns.barplot(data=feature_importance_rf, x='importance', y='feature', ax=axes[0], palette='viridis')
axes[0].set_title('Random Forest Feature Importance', fontweight='bold')
axes[0].set_xlabel('Importance')

# Gradient Boosting Feature Importance
gb_model = models['Gradient Boosting']
feature_importance_gb = pd.DataFrame({
    'feature': x.columns,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

sns.barplot(data=feature_importance_gb, x='importance', y='feature', ax=axes[1], palette='plasma')
axes[1].set_title('Gradient Boosting Feature Importance', fontweight='bold')
axes[1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Best Model Selection ---
best_model_idx = results_df['f1_score'].idxmax()
best_model_name = results_df.loc[best_model_idx, 'model_name']
best_model = models[best_model_name]

print(f"\n🏆 Best Model: {best_model_name}")
print(f"F1-Score: {results_df.loc[best_model_idx, 'f1_score']:.4f}")
print(f"Accuracy: {results_df.loc[best_model_idx, 'accuracy']:.4f}")

# --- Enhanced Interactive Prediction Function ---
def predict_diabetes_enhanced():
    """Enhanced prediction function with better user experience"""
    print("\n" + "="*60)
    print("🏥 DIABETES PREDICTION SYSTEM")
    print("="*60)
    print("Enter the following patient data to predict diabetes risk:")
    print("(Press Enter to use default values for testing)")
    
    try:
        # Get user input with default values for testing
        Pregnancies = input("Pregnancies (default: 1): ").strip()
        Pregnancies = int(Pregnancies) if Pregnancies else 1
        
        Glucose = input("Glucose (default: 120): ").strip()
        Glucose = float(Glucose) if Glucose else 120.0
        
        BloodPressure = input("Blood Pressure (default: 70): ").strip()
        BloodPressure = float(BloodPressure) if BloodPressure else 70.0
        
        SkinThickness = input("Skin Thickness (default: 20): ").strip()
        SkinThickness = float(SkinThickness) if SkinThickness else 20.0
        
        Insulin = input("Insulin (default: 80): ").strip()
        Insulin = float(Insulin) if Insulin else 80.0
        
        BMI = input("BMI (default: 25): ").strip()
        BMI = float(BMI) if BMI else 25.0
        
        DiabetesPedigreeFunction = input("Diabetes Pedigree Function (default: 0.5): ").strip()
        DiabetesPedigreeFunction = float(DiabetesPedigreeFunction) if DiabetesPedigreeFunction else 0.5
        
        Age = input("Age (default: 35): ").strip()
        Age = int(Age) if Age else 35
        
    except ValueError:
        print("❌ Invalid input. Please enter valid numeric values.")
        return

    # Create patient data
    patient_data = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                                  Insulin, BMI, DiabetesPedigreeFunction, Age]],
                                columns=x.columns)

    # Make prediction
    prediction = best_model.predict(patient_data)[0]
    prediction_proba = best_model.predict_proba(patient_data)[0] if hasattr(best_model, 'predict_proba') else None

    # Display results
    print("\n" + "="*60)
    print("📊 PREDICTION RESULTS")
    print("="*60)
    
    if prediction == 1:
        print("🛑 HIGH RISK: The model predicts that the patient HAS diabetes.")
        if prediction_proba is not None:
            risk_percentage = prediction_proba[1] * 100
            print(f"Risk Probability: {risk_percentage:.1f}%")
    else:
        print("✅ LOW RISK: The model predicts that the patient does NOT have diabetes.")
        if prediction_proba is not None:
            risk_percentage = prediction_proba[1] * 100
            print(f"Risk Probability: {risk_percentage:.1f}%")
    
    # Risk level interpretation
    if prediction_proba is not None:
        risk_percentage = prediction_proba[1] * 100
        if risk_percentage < 25:
            risk_level = "LOW"
            emoji = "🟢"
        elif risk_percentage < 50:
            risk_level = "MODERATE"
            emoji = "🟡"
        elif risk_percentage < 75:
            risk_level = "HIGH"
            emoji = "🟠"
        else:
            risk_level = "VERY HIGH"
            emoji = "🔴"
        
        print(f"{emoji} Risk Level: {risk_level}")
    
    print("\n📋 Patient Data Summary:")
    print(f"Age: {Age} years")
    print(f"Glucose: {Glucose} mg/dL")
    print(f"BMI: {BMI}")
    print(f"Blood Pressure: {BloodPressure} mmHg")

# --- Interactive Loop ---
print("\n🚀 Starting interactive prediction mode...")
while True:
    predict_diabetes_enhanced()
    again = input("\nDo you want to test another patient? (yes/no): ").strip().lower()
    if again not in ['yes', 'y']:
        print("\n👋 Thank you for using the Diabetes Prediction System!")
        print("Stay healthy! 😊")
        break

print("\n📁 All visualizations have been saved to the current directory.")
print("📊 Generated files:")
print("- correlation_heatmap.png")
print("- outcome_distribution.png") 
print("- feature_distributions.png")
print("- age_analysis.png")
print("- glucose_analysis.png")
print("- confusion_matrix_*.png")
print("- roc_curve_*.png")
print("- pr_curve_*.png")
print("- model_comparison.png")
print("- feature_importance.png")