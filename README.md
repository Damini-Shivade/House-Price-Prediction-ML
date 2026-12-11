# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview
This project uses beginner-level Machine Learning to predict house prices based on different features such as square footage, number of bedrooms, house age, and location.

A Linear Regression algorithm from Scikit-learn is used to train the model and generate house price predictions.

## 🛠️ Technologies Used
- Python
- Pandas
- Scikit-learn

## 📂 Dataset Features
The dataset contains the following features:

| Feature | Description |
|---|---|
| Square_Feet | Area of the house |
| Bedrooms | Number of bedrooms |
| Age_Years | Age of the house |
| Location | Location of the property |
| Price_USD | Target variable (house price) |

## ⚙️ Project Workflow

1. Loaded and explored the dataset using Pandas.
2. Identified and handled missing values.
3. Applied categorical encoding using One-Hot Encoding.
4. Scaled numerical features using StandardScaler.
5. Split the dataset into training and testing sets.
6. Trained a Linear Regression model.
7. Generated predictions on test data.
8. Evaluated model performance using regression metrics.

## 🤖 Machine Learning Algorithm
**Linear Regression**

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values by learning relationships between input features and the target variable.

## 📊 Model Evaluation
The model performance is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## 🚀 How to Run the Project

### 1. Clone the repository

git clone https://github.com/Damini-Shivade/House-Price-Prediction-ML.git

### 2. Navigate to the project folder
cd House-Price-Prediction-ML

### 3. Install dependencies
pip install pandas scikit-learn 

### 4. Run the Python file
python house_price_prediction.py


### 🎯 Learning Outcomes
- Understanding supervised Machine Learning.
- Performing data preprocessing.
- Handling missing values.
- Encoding categorical variables.
- Feature scaling.
- Training and evaluating a Linear Regression model.
