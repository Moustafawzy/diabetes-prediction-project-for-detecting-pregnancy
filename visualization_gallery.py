#!/usr/bin/env python3
"""
Diabetes Prediction Project - Visualization Gallery
This script generates and displays all project visualizations in a comprehensive gallery.
"""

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
import warnings
warnings.filterwarnings('ignore')

# Set style for professional visualizations
plt.style.use('default')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 12
sns.set_palette("husl")

def create_sample_data():
    """Create realistic sample diabetes data for demonstration"""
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
    
    # Create target variable based on realistic rules
    glucose_risk = (data['Glucose'] > 140).astype(int)
    age_risk = (data['Age'] > 45).astype(int)
    bmi_risk = (data['BMI'] > 30).astype(int)
    bp_risk = (data['BloodPressure'] > 80).astype(int)
    
    # Combine risk factors with realistic probabilities
    risk_score = glucose_risk * 2 + age_risk + bmi_risk + bp_risk
    data['Outcome'] = (risk_score >= 3).astype(int)
    
    return pd.DataFrame(data)

def generate_data_analysis_plots(data):
    """Generate all data analysis visualizations"""
    print("📊 Generating Data Analysis Visualizations...")
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = data.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                linewidths=0.5, cmap='coolwarm', center=0, square=True)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('gallery_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Outcome Distribution
    plt.figure(figsize=(10, 6))
    outcome_counts = data['Outcome'].value_counts()
    colors = ['#2E8B57', '#DC143C']
    plt.pie(outcome_counts.values, labels=['No Diabetes', 'Diabetes'], autopct='%1.1f%%', 
            colors=colors, startangle=90, explode=(0.05, 0.05))
    plt.title('Diabetes Outcome Distribution', fontsize=16, fontweight='bold', pad=20)
    plt.axis('equal')
    plt.savefig('gallery_outcome_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Feature distributions by outcome
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    
    for i, feature in enumerate(features):
        row = i // 4
        col = i % 4
        
        sns.violinplot(data=data, x='Outcome', y=feature, ax=axes[row, col], 
                      palette=['#2E8B57', '#DC143C'])
        axes[row, col].set_title(f'{feature} by Outcome', fontweight='bold')
        axes[row, col].set_xlabel('Outcome (0=No Diabetes, 1=Diabetes)')
        axes[row, col].set_ylabel(feature)
    
    plt.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('gallery_feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Age analysis
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.histplot(data=data, x='Age', hue='Outcome', multiple="stack", 
                palette=['#2E8B57', '#DC143C'])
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
    plt.savefig('gallery_age_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Glucose and BMI relationships
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=data, x='Glucose', y='BMI', hue='Outcome', 
                   palette=['#2E8B57', '#DC143C'], alpha=0.7)
    plt.title('Glucose vs BMI by Outcome', fontweight='bold')
    
    plt.subplot(1, 2, 2)
    sns.scatterplot(data=data, x='Age', y='Glucose', hue='Outcome', 
                   palette=['#2E8B57', '#DC143C'], alpha=0.7)
    plt.title('Age vs Glucose by Outcome', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('gallery_glucose_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_model_evaluation_plots(data):
    """Generate all model evaluation visualizations"""
    print("🤖 Generating Model Evaluation Visualizations...")
    
    # Prepare data
    X = data.drop(['Outcome', 'Age_Group'], axis=1, errors='ignore')
    y = data['Outcome']
    
    # Apply oversampling
    ros = RandomOverSampler(random_state=42)
    X_res, y_res = ros.fit_resample(X, y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Support Vector Machine': SVC(random_state=42, probability=True),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = []
    
    # Train and evaluate models
    for model_name, model in models.items():
        print(f"Training {model_name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # ROC and PR AUC
        roc_auc = None
        pr_auc = None
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = auc(recall_curve, precision_curve)
        
        results.append({
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'model': model,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        })
    
    results_df = pd.DataFrame(results)
    
    # 1. Model Performance Comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy Comparison
    axes[0, 0].bar(results_df['model_name'], results_df['accuracy'], 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    axes[0, 0].set_title('Model Accuracy Comparison', fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Precision, Recall, F1 Comparison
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
    
    # ROC AUC Comparison
    axes[1, 0].bar(results_df['model_name'], results_df['roc_auc'], 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    axes[1, 0].set_title('ROC AUC Comparison', fontweight='bold')
    axes[1, 0].set_ylabel('ROC AUC')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # PR AUC Comparison
    axes[1, 1].bar(results_df['model_name'], results_df['pr_auc'], 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    axes[1, 1].set_title('Precision-Recall AUC Comparison', fontweight='bold')
    axes[1, 1].set_ylabel('PR AUC')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('gallery_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Feature Importance Analysis
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Random Forest Feature Importance
    rf_result = results_df[results_df['model_name'] == 'Random Forest'].iloc[0]
    rf_model = rf_result['model']
    feature_importance_rf = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    sns.barplot(data=feature_importance_rf, x='importance', y='feature', ax=axes[0], palette='viridis')
    axes[0].set_title('Random Forest Feature Importance', fontweight='bold')
    axes[0].set_xlabel('Importance')
    
    # Gradient Boosting Feature Importance
    gb_result = results_df[results_df['model_name'] == 'Gradient Boosting'].iloc[0]
    gb_model = gb_result['model']
    feature_importance_gb = pd.DataFrame({
        'feature': X.columns,
        'importance': gb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    sns.barplot(data=feature_importance_gb, x='importance', y='feature', ax=axes[1], palette='plasma')
    axes[1].set_title('Gradient Boosting Feature Importance', fontweight='bold')
    axes[1].set_xlabel('Importance')
    
    plt.tight_layout()
    plt.savefig('gallery_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Confusion Matrices
    for i, result in enumerate(results):
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, result['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Diabetes', 'Diabetes'],
                    yticklabels=['No Diabetes', 'Diabetes'])
        plt.title(f'Confusion Matrix - {result["model_name"]}', fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f'gallery_confusion_matrix_{result["model_name"].replace(" ", "_").lower()}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    # 4. ROC Curves
    plt.figure(figsize=(10, 8))
    for result in results:
        if result['y_pred_proba'] is not None:
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{result["model_name"]} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison', fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig('gallery_roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Precision-Recall Curves
    plt.figure(figsize=(10, 8))
    for result in results:
        if result['y_pred_proba'] is not None:
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, result['y_pred_proba'])
            pr_auc = auc(recall_curve, precision_curve)
            plt.plot(recall_curve, precision_curve, lw=2,
                    label=f'{result["model_name"]} (AUC = {pr_auc:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves Comparison', fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.savefig('gallery_pr_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results_df

def main():
    """Main function to generate the complete visualization gallery"""
    print("🎨 Diabetes Prediction Project - Visualization Gallery")
    print("=" * 60)
    print("This script generates a comprehensive gallery of all project visualizations.")
    print("All images will be saved with 'gallery_' prefix for easy identification.\n")
    
    # Create sample data
    print("📊 Creating sample diabetes dataset...")
    data = create_sample_data()
    print(f"Dataset shape: {data.shape}")
    print(f"Diabetes cases: {data['Outcome'].sum()} ({data['Outcome'].mean()*100:.1f}%)")
    
    # Generate data analysis visualizations
    generate_data_analysis_plots(data)
    
    # Generate model evaluation visualizations
    results_df = generate_model_evaluation_plots(data)
    
    # Display results summary
    print("\n📊 Model Performance Summary:")
    print(results_df[['model_name', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']].round(4))
    
    # Find best model
    best_model_idx = results_df['f1_score'].idxmax()
    best_model_name = results_df.loc[best_model_idx, 'model_name']
    print(f"\n🏆 Best Model (by F1-Score): {best_model_name}")
    print(f"F1-Score: {results_df.loc[best_model_idx, 'f1_score']:.4f}")
    print(f"Accuracy: {results_df.loc[best_model_idx, 'accuracy']:.4f}")
    
    print("\n✅ Visualization Gallery completed successfully!")
    print("📁 Generated gallery files:")
    print("  - gallery_correlation_heatmap.png")
    print("  - gallery_outcome_distribution.png")
    print("  - gallery_feature_distributions.png")
    print("  - gallery_age_analysis.png")
    print("  - gallery_glucose_analysis.png")
    print("  - gallery_model_comparison.png")
    print("  - gallery_feature_importance.png")
    print("  - gallery_confusion_matrix_*.png")
    print("  - gallery_roc_curves.png")
    print("  - gallery_pr_curves.png")
    
    print("\n🎯 Gallery Features:")
    print("  - Professional styling and color schemes")
    print("  - High-resolution images (300 DPI)")
    print("  - Comprehensive model evaluation")
    print("  - Detailed data analysis")
    print("  - Ready for presentations and documentation")

if __name__ == "__main__":
    main() 