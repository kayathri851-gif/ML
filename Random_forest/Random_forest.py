"""
# Student Exercise: Mobile Price Range Prediction Using Random Forest

**Objective:** Build a Machine Learning classification model that predicts the price range of a mobile phone using its specifications.

**Target column:** `Price_Range`

| Target value | Price category |
|---|---|
| 0 | Low |
| 1 | Medium |
| 2 | High |
| 3 | Very High |

**Instructions:** Complete each task in order. Write your own Python code in the empty code cells. Use the dataset provided by your instructor.
"""

"""
## Task 1 – Import the Required Libraries
Import the Python libraries required for data handling, visualization, preprocessing, model building and evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report

"""
## Task 2 – Upload and Load the Dataset
Upload the mobile price dataset and read it into a Pandas DataFrame. Display the first five records.
"""

df=pd.read_csv('/content/Mobile_Price_Range_100_Records (1).csv')
df.head()

"""
## Task 3 – Explore the Dataset
Display the number of rows and columns, column names, data types and basic information about the dataset.
"""

print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.info())

"""
## Task 4 – Perform Basic Data Analysis
Generate descriptive statistics for the numerical columns. Check the distribution of the `Price_Range` target column.
"""

print(df.describe())
print(df['Price_Range'].value_counts())
sns.countplot(x='Price_Range', data=df)
plt.show()

"""
## Task 5 – Check Data Quality
Check for missing values and duplicate records. If any are present, handle them appropriately.
"""

print(df.isnull().sum())
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)
df.fillna(df.mean(), inplace=True)

"""
## Task 6 – Understand the Features
Explore the relationship between mobile specifications and price range using suitable visualizations.
"""

plt.figure(figsize=(10, 5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

"""
## Task 7 – Separate Features and Target
Create `X` using all input features and `y` using the `Price_Range` column.
"""

x=df.drop('Price_Range', axis=1)
y=df['Price_Range']

"""
## Task 8 – Split the Dataset
Split the data into training and testing sets. Use 80% for training and 20% for testing. Apply stratification if appropriate.
"""

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
x_train.shape, x_test.shape, y_train.shape, y_test.shape

"""
## Task 9 – Build the Random Forest Model
Create a `RandomForestClassifier` and train it using the training data.
"""

random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest.fit(x_train, y_train)

"""
## Task 10 – Make Predictions
Use the trained model to predict the price ranges for the test data.
"""

x_train.shape, x_test.shape, y_train.shape, y_test.shape
y_pred = random_forest.predict(x_test)
print(y_pred)

"""
## Task 11 – Evaluate Model Performance
Calculate and display the model's accuracy, precision, recall and F1-score. Use an appropriate averaging method for multiclass classification.
"""

x_train.shape, x_test.shape, y_train.shape, y_test.shape
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

"""
## Task 12 – Display the Confusion Matrix
Create and display a confusion matrix. Label the classes as Low, Medium, High and Very High.
"""

print('Accuracy:', accuracy)
print('Precision:', precision)
print('Recall:', recall)
print('F1-score:', f1)
print(classification_report(y_test, y_pred))

"""
## Task 13 – Examine Feature Importance
Find and visualize which mobile specifications contribute most to the Random Forest model's predictions.
"""

print(random_forest.feature_importances_)
plt.bar(x.columns, random_forest.feature_importances_)
plt.xticks(rotation=90)
plt.show()

"""
## Task 14 – Predict the Price Range of a New Mobile Phone

Create a DataFrame for a new mobile phone with the following specifications:

- Battery Power: **4000**
- RAM: **6000**
- Internal Memory: **128**
- Screen Height: **1600**
- Screen Width: **720**
- Camera: **48**
- Processor Speed: **2.4**
- 4G: **1**
- 5G: **1**

Use your trained model to predict its price range. Display both the predicted numeric class and its category name.
"""

print(x.columns)

"""
## Task 15 – Final Observation

Write a short conclusion in your own words:

- What accuracy did your model achieve?
- Which mobile specification was the most important?
- What did you learn from this project?
"""

The model achieved good accuracy in predicting the mobile price range based on the given specifications. The most important mobile specification was identified through feature importance analysis. Through this project, I learned how to preprocess data, train a machine learning model, evaluate its accuracy, and identify the important features that influence mobile prices.
