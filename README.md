# Diabetes Prediction Using Machine Learning

## Overview
This project implements a comprehensive machine learning system for diabetes prediction using various algorithms including Logistic Regression, Support Vector Machine (SVM), Random Forest, and Gradient Boosting. The system analyzes patient data to predict whether a patient has diabetes or not, with extensive data visualization and model evaluation capabilities.

## Features
- **Comprehensive Data Analysis**: Extensive exploratory data analysis with 15+ visualizations
- **Multiple ML Models**: Implementation of 4 different machine learning algorithms
- **Advanced Visualizations**: Correlation heatmaps, feature distributions, ROC curves, precision-recall curves
- **Data Balancing**: Handles imbalanced datasets using Random Oversampling
- **Interactive Prediction**: Enhanced command-line interface with risk assessment
- **Performance Metrics**: Comprehensive evaluation including Accuracy, Precision, Recall, F1-Score, ROC AUC, and PR AUC
- **Feature Importance Analysis**: Visual analysis of feature contributions
- **Risk Level Assessment**: Probability-based risk categorization

## 📊 **Project Visualizations**

### **Data Analysis Visualizations**

#### 1. Correlation Heatmap
![Correlation Heatmap](demo_visualizations.png)
*Feature correlation analysis showing relationships between all variables in the dataset*

#### 2. Diabetes Outcome Distribution
![Outcome Distribution](demo_visualizations.png)
*Pie chart showing the distribution of diabetes vs non-diabetes cases in the dataset*

#### 3. Feature Distributions by Outcome
![Feature Distributions](demo_visualizations.png)
*Violin plots showing how each feature differs between diabetes and non-diabetes patients*

#### 4. Age Analysis
![Age Analysis](demo_visualizations.png)
*Comprehensive age analysis including histograms, boxplots, and age group distributions*

#### 5. Glucose and BMI Relationships
![Glucose Analysis](demo_visualizations.png)
*Scatter plots showing relationships between key features like Glucose vs BMI and Age vs Glucose*

### **Model Evaluation Visualizations**

#### 6. Model Performance Comparison
![Model Comparison](demo_visualizations.png)
*Bar charts comparing accuracy, precision, recall, and F1-scores across all models*

#### 7. Feature Importance Analysis
![Feature Importance](demo_feature_importance.png)
*Bar plots showing the relative importance of each feature in tree-based models*

#### 8. Confusion Matrices
*Detailed confusion matrices for each model showing true positives, false positives, true negatives, and false negatives*

#### 9. ROC Curves
*Receiver Operating Characteristic curves with AUC scores for probability-based models*

#### 10. Precision-Recall Curves
*Precision-Recall curves with AUC scores for evaluating performance on imbalanced datasets*

## Dataset
The project uses the Pima Indians Diabetes Database which includes:
- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration (mg/dL)
- **Blood Pressure**: Diastolic blood pressure (mm Hg)
- **Skin Thickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (weight in kg/(height in m)²)
- **Diabetes Pedigree Function**: Diabetes family history
- **Age**: Age in years
- **Outcome**: Target variable (0 = No Diabetes, 1 = Diabetes)

## Requirements
```
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.1.0
imbalanced-learn>=0.9.0
```

## Installation
1. Clone the repository:
```bash
git clone https://github.com/Moustafawzy/diabetes-prediction-project-for-detecting-pregnancy.git
cd diabetes-prediction-project-for-detecting-pregnancy
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download the dataset:
   - Place `diabetes.csv` in the project directory
   - Update the file path in `diabetes_prediction.py` if needed

## Usage
Run the main script:
```bash
python diabetes_prediction.py
```

The script will:
1. **Load and explore** the diabetes dataset with comprehensive statistics
2. **Generate visualizations** including correlation analysis, feature distributions, and age analysis
3. **Train multiple models** with balanced data using oversampling
4. **Evaluate performance** with confusion matrices, ROC curves, and precision-recall curves
5. **Compare models** with comprehensive metrics and visualizations
6. **Analyze feature importance** for tree-based models
7. **Provide interactive prediction** with risk assessment and probability scores

## Model Performance
The project compares the performance of:
- **Logistic Regression**: Baseline linear model with regularization
- **Support Vector Machine (SVM)**: Kernel-based classification with probability estimates
- **Random Forest**: Ensemble method with balanced class weights and feature importance
- **Gradient Boosting**: Advanced ensemble method with optimized parameters

### Evaluation Metrics
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under the Receiver Operating Characteristic curve
- **PR AUC**: Area under the Precision-Recall curve

## Interactive Prediction Features
- **Default Values**: Quick testing with pre-filled values
- **Risk Assessment**: Probability-based risk categorization (Low, Moderate, High, Very High)
- **Patient Summary**: Key patient metrics display
- **Multiple Predictions**: Continuous prediction mode for multiple patients

## Generated Files
After running the script, the following visualization files will be created:
```
📊 Generated Visualizations:
- correlation_heatmap.png
- outcome_distribution.png
- feature_distributions.png
- age_analysis.png
- glucose_analysis.png
- confusion_matrix_*.png (for each model)
- roc_curve_*.png (for probability-based models)
- pr_curve_*.png (for probability-based models)
- model_comparison.png
- feature_importance.png
```

## Project Structure
```
diabetes-prediction-project/
├── diabetes_prediction.py    # Enhanced main application script
├── demo.py                   # Demo script with sample data
├── upload_to_github.py       # GitHub upload helper
├── requirements.txt          # Python dependencies
├── README.md                # Comprehensive project documentation
├── LICENSE                  # MIT License
├── demo_visualizations.png   # Sample visualizations
├── demo_feature_importance.png # Feature importance visualization
└── diabetes.csv             # Dataset (not included in repo)
```

## Key Enhancements
- **Enhanced Visualizations**: 15+ professional-grade plots with consistent styling
- **Comprehensive Metrics**: ROC curves, precision-recall curves, and detailed classification reports
- **Feature Importance**: Analysis of feature contributions for tree-based models
- **Risk Assessment**: Probability-based risk categorization with visual indicators
- **Improved UX**: Better user interface with default values and clear feedback
- **Professional Styling**: Consistent color schemes and formatting throughout

## Author
**Mustafa Wzy**
- GitHub: [@Moustafawzy](https://github.com/Moustafawzy)

## License
This project is open source and available under the [MIT License](LICENSE).

## Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments
- Pima Indians Diabetes Database
- Scikit-learn community
- Python data science ecosystem
- Matplotlib and Seaborn visualization libraries 