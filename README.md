# 📊 Linear Regression – Study Hours vs. Score

A small machine learning project using **Python**, **pandas**, **NumPy**, **scikit-learn** and **matplotlib**.  
Goal: Predict test scores (`score`) based on study time (`study_hours`).

---

## 🧠 Project Description

This project demonstrates step by step how to build a simple linear regression model:
- Dataset with 20 students (study hours & scores)
- Simulated data with noise for more realistic values
- Training and test split (80% / 20%)
- Model training using `LinearRegression()`
- Evaluation using MSE and R
- Visualization of the results with Matplotlib

---

## 🧩 Project Structure

```bash
linear-regression/
├── data/
│   ├── study_scores.csv
│   
├── src/
│   ├── make_data.py
│   └── train_test.py
├── img.png
├── README.md
└── requirements.txt
```

## 📈 Results
Example Output:

w = 7.16

b = 8.65

MSE = 10.558

R² = 0.990

The red line accurately captures the trend — the model explains about 97% of the variance.

## 🖼️ Visualization
! [Lineare Regression Plot](img.png)

## ⚙️ Installation & Execution
```bash
pip install -r requirements.txt
python src/make_data.py
python src/train_test.py

