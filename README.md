# Task 1 – Data Cleaning & Preprocessing  
AI & ML Internship – Elevate Labs

This repository contains the complete solution for **Task 1: Data Cleaning and Preprocessing**, using the **Titanic dataset**.

---

## 🔍 Objective
Learn how to clean and prepare raw data for Machine Learning.

---

## 🛠 Tools Used
- Python  
- Pandas  
- NumPy  
- Seaborn  
- Matplotlib  
- Scikit-learn  

---

## 📌 Steps Performed

### 1. Import & explore dataset  
- Check null values  
- Check data types  
- Summary statistics  

### 2. Handle missing values  
- Age → median  
- Embarked → mode  
- Fare → median  
- Dropped Cabin (too many nulls)

### 3. Encode categorical variables  
- Label encoding (Sex)  
- One-hot encoding (Embarked)

### 4. Outlier Detection  
- Boxplots  
- IQR method  

### 5. Feature Scaling  
- StandardScaler for Age and Fare  

---

## 📁 Files in This Repository

| File | Description |
|------|-------------|
| `cleaning_preprocessing.ipynb` | Jupyter Notebook with full preprocessing workflow |
| `clean_titanic.py` | Python script version of the same workflow |
| `requirements.txt` | Dependencies |
| `cleaned_titanic.csv` | Output after preprocessing |
| `data/titanic.csv` | Input dataset |

---

## 📥 How to Run

```bash
pip install -r requirements.txt
python clean_titanic.py


or open the Notebook:

jupyter notebook cleaning_preprocessing.ipynb



Snehajii
AI & ML Internship — Task 1


---

# ✅ **3. clean_titanic.py (full script)**

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/titanic.csv")

print("Initial Info:")
print(df.info())
print(df.isnull().sum())

# =============================
# HANDLE MISSING VALUES
# =============================
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# Drop Cabin (too many missing values)
df.drop(columns=['Cabin'], inplace=True, errors='ignore')

# =============================
# ENCODING CATEGORICAL VALUES
# =============================
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# =============================
# OUTLIER REMOVAL (IQR METHOD)
# =============================
def remove_outliers(col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[col] >= lower) & (df[col] <= upper)]

df = remove_outliers('Fare')

# =============================
# SCALING
# =============================
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# Save clean dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaning Complete! Saved as cleaned_titanic.csv")

✅ 4. Jupyter Notebook (cleaning_preprocessing.ipynb).

Notebook includes:
✔ Markdown explanations
✔ Visualizations
✔ Step-by-step cleaning
✔ Final cleaned dataset

