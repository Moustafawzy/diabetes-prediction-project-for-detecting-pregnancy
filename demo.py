#!/usr/bin/env python3
"""
Diabetes Prediction Project Demo
This script demonstrates the project capabilities using sample data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def create_sample_data():
    """Create sample diabetes data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate realistic sample data
    data = {
        'Pregnancies': np.random.poisson(3, n_samples),
        'Glucose': np.random.normal(120, 30, n_samples),
        'BloodPressure': np.random.normal(70, 12, n_samples),
        'SkinThickness': np.random.normal(20, 10, n_samples),
        'Insulin': np.random.normal(80, 40, n_samples),
        'BMI': np.random.normal(32, 7, n_samples),
        'DiabetesPedigreeFunction': np.random.exponential(0.5, n_samples),
        'Age': np.random.normal(33, 12, n_samples)
    }
    
    # Create target variable based on some rules
    glucose_risk = (data['Glucose'] > 140).astype(int)
    age_risk = (data['Age'] > 45).astype(int)
    bmi_risk = (data['BMI'] > 30).astype(int)
    
    # Combine risk factors
    risk_score = glucose_risk + age_risk + bmi_risk
    data['Outcome'] = (risk_score >= 2).astype(int)
    
    return pd.DataFrame(data)

def main():
    print("🏥 Diabetes Prediction Project Demo")
    print("=" * 50)
    print("This demo shows the project capabilities using sample data.")
    print("For full functionality, run the main script with the actual dataset.\n")
    
    # Create sample data
    print("📊 Generating sample diabetes dataset...")
    data = create_sample_data()
    
    print(f"Dataset shape: {data.shape}")
    print(f"Diabetes cases: {data['Outcome'].sum()} ({data['Outcome'].mean()*100:.1f}%)")
    
    # Basic visualization
    plt.figure(figsize=(12, 8))
    
    # Outcome distribution
    plt.subplot(2, 2, 1)
    data['Outcome'].value_counts().plot(kind='pie', autopct='%1.1f%%', 
                                       colors=['#2E8B57', '#DC143C'])
    plt.title('Sample Data: Diabetes Outcome Distribution')
    
    # Glucose distribution
    plt.subplot(2, 2, 2)
    plt.hist(data['Glucose'], bins=30, alpha=0.7, color='skyblue')
    plt.title('Sample Data: Glucose Distribution')
    plt.xlabel('Glucose (mg/dL)')
    
    # Age vs Glucose scatter
    plt.subplot(2, 2, 3)
    plt.scatter(data['Age'], data['Glucose'], c=data['Outcome'], 
               alpha=0.6, cmap='RdYlBu')
    plt.title('Sample Data: Age vs Glucose')
    plt.xlabel('Age')
    plt.ylabel('Glucose (mg/dL)')
    
    # BMI distribution
    plt.subplot(2, 2, 4)
    plt.hist(data['BMI'], bins=30, alpha=0.7, color='lightgreen')
    plt.title('Sample Data: BMI Distribution')
    plt.xlabel('BMI')
    
    plt.tight_layout()
    plt.savefig('demo_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Simple model demonstration
    print("\n🤖 Training a simple Random Forest model...")
    
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
    plt.title('Sample Model: Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('demo_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Demo prediction
    print("\n🔮 Demo Prediction:")
    print("Sample patient data:")
    sample_patient = {
        'Pregnancies': 2,
        'Glucose': 150,
        'BloodPressure': 85,
        'SkinThickness': 25,
        'Insulin': 100,
        'BMI': 35,
        'DiabetesPedigreeFunction': 0.6,
        'Age': 45
    }
    
    for key, value in sample_patient.items():
        print(f"  {key}: {value}")
    
    prediction = model.predict([list(sample_patient.values())])[0]
    probability = model.predict_proba([list(sample_patient.values())])[0]
    
    print(f"\nPrediction: {'Diabetes' if prediction == 1 else 'No Diabetes'}")
    print(f"Confidence: {max(probability)*100:.1f}%")
    
    print("\n✅ Demo completed successfully!")
    print("📁 Generated files:")
    print("  - demo_visualizations.png")
    print("  - demo_feature_importance.png")
    print("\n🚀 To run the full project with real data:")
    print("  1. Download the diabetes dataset")
    print("  2. Place it as 'diabetes.csv' in the project directory")
    print("  3. Run: python diabetes_prediction.py")

if __name__ == "__main__":
    main() 