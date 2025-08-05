# Diabetes Prediction Using Machine Learning

## Overview
This project implements a machine learning system for diabetes prediction using various algorithms including Logistic Regression, Support Vector Machine (SVM), Random Forest, and Gradient Boosting. The system analyzes patient data to predict whether a patient has diabetes or not.

## Features
- **Data Analysis**: Comprehensive exploratory data analysis with visualizations
- **Multiple ML Models**: Implementation of 4 different machine learning algorithms
- **Data Balancing**: Handles imbalanced datasets using Random Oversampling
- **Interactive Prediction**: Command-line interface for predicting new patient outcomes
- **Performance Metrics**: Accuracy, Recall, and F1-Score evaluation

## Dataset
The project uses the Pima Indians Diabetes Database which includes:
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI (Body Mass Index)
- Diabetes Pedigree Function
- Age
- Outcome (Target variable: 0 = No Diabetes, 1 = Diabetes)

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
git clone https://github.com/Moustafawzy/Interpretable-Churn-Prediction-Using-Machine-Learning-.git
cd Interpretable-Churn-Prediction-Using-Machine-Learning-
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
1. Load and explore the diabetes dataset
2. Perform data visualization and correlation analysis
3. Train multiple machine learning models
4. Compare model performance
5. Provide an interactive interface for new patient predictions

## Model Performance
The project compares the performance of:
- **Logistic Regression**: Baseline linear model
- **Support Vector Machine (SVM)**: Kernel-based classification
- **Random Forest**: Ensemble method with balanced class weights
- **Gradient Boosting**: Advanced ensemble method

## Features
- **Data Visualization**: Correlation heatmaps, distribution plots, box plots
- **Model Evaluation**: Confusion matrices, accuracy, recall, and F1-score
- **Interactive Prediction**: Real-time patient data input and prediction
- **Data Balancing**: Random oversampling to handle class imbalance

## Project Structure
```
diabetes-prediction-project/
├── diabetes_prediction.py    # Main application script
├── requirements.txt          # Python dependencies
├── README.md                # Project documentation
└── diabetes.csv             # Dataset (not included in repo)
```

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