# 📊 Linear Regression: Predicting Height from Weight

This project demonstrates **Linear Regression** using Python, where we predict a person's height based on their weight.  

We use:
- **Pandas** & **NumPy** for data handling
- **Matplotlib** & **Seaborn** for visualization
- **Scikit-learn** for machine learning
- **Statsmodels** for detailed statistical analysis

---

## 📂 Project Structure
linear-regression-height-weight/
│── height-weight.csv # Dataset
│── linear_regression.py # Main script
│── requirements.txt # Dependencies
│── README.md # Project documentation

yaml
Copy code

---

## ⚡ Features
- Data exploration & visualization  
- Correlation analysis  
- Train-test split & standardization  
- Linear Regression model training  
- Model evaluation (MSE, MAE, RMSE, R², Adjusted R²)  
- OLS Regression Summary with **Statsmodels**  
- Visualization of regression line, actual vs predicted values, residuals  
- Predictions on new unseen data  

---

## 📈 Sample Results
### Scatter Plot with Regression Line
![Regression Plot](plots/regression_plot.png)

### Actual vs Predicted
![Actual vs Predicted](plots/actual_vs_predicted.png)

---

## 🛠️ Installation
Clone the repository:

```bash
git clone https://github.com/username/linear-regression-height-weight.git
cd linear-regression-height-weight
Install dependencies:

bash
Copy code
pip install -r requirements.txt
▶️ Usage
Run the script:

bash
Copy code
python linear_regression.py
📊 Example Predictions
For new weights [50, 60, 72, 85] kg, the model predicts heights:


Copy code
PredictedHeight for Weight=50 kg: XX.XX cm
Predicted Height for Weight=60 kg: XX.XX cm
Predicted Height for Weight=72 kg: XX.XX cm
Predicted Height for Weight=85 kg: XX.XX cm