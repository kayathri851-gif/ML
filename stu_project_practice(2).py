# Converted from: stu_project_practice(2).ipynb
# Jupyter Notebook -> Python script

# # Student Mini-Project: Salary Increment Prediction using Logistic Regression
# 
# ## Project Assignment
# 
# ### Problem Statement
# An organization wants to understand whether an employee will receive a salary increment based on their years of work experience and performance score.
# 
# Your task is to build a **Logistic Regression classification model** that predicts whether an employee will receive a salary increment.
# 
# ### Prediction Output
# - `0` – No Increment
# - `1` – Increment
# 
# **Important:** This is an educational exercise using a small sample dataset. It does not represent real salary or HR decisions.
# 
# ---
# 
# ## What You Need to Do
# 
# Complete the following tasks independently. Write your own Python code in the empty cells provided.
# 
# 1. Import the required Python libraries.
# 2. Create the dataset using Pandas.
# 3. Display the dataset and explore its first five rows.
# 4. Check the dataset shape and missing values.
# 5. Separate the input features (`X`) and target (`y`).
# 6. Split the dataset into training data (80%) and testing data (20%).
# 7. Create and train a Logistic Regression model.
# 8. Predict the results for the test data.
# 9. Evaluate the model using accuracy.
# 10. Display the confusion matrix.
# 11. Predict whether a new employee will receive an increment.
# 
# ---
# 
# ## Dataset Information
# 
# Use the following sample records to create your DataFrame.
# 
# | Experience (Years) | Performance Score | Increment |
# |---:|---:|---:|
# | 1 | 35 | 0 |
# | 2 | 40 | 0 |
# | 3 | 45 | 0 |
# | 4 | 50 | 0 |
# | 5 | 60 | 1 |
# | 6 | 70 | 1 |
# | 7 | 75 | 1 |
# | 8 | 80 | 1 |
# | 9 | 90 | 1 |
# | 10 | 95 | 1 |
# 
# ### Features and Target
# - Input features: `Experience`, `Performance`
# - Target column: `Increment`
# 
# ---
# 
# ## Task 1 – Import Libraries
# 
# Import the required libraries:
# 
# - Pandas
# - Matplotlib
# - `train_test_split`
# - `LogisticRegression`
# - `accuracy_score`
# - `confusion_matrix` and `ConfusionMatrixDisplay`
# 
# Write your import statements in the cell below.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ## Task 2 – Create the Dataset
# 
# Create a Pandas DataFrame named `df` using the 10 sample records provided above.
# 
# Display the complete dataset.

# Create the DataFrame and display it
df = pd.read_csv('Salary_Increment_Dataset.csv')
df

# ## Task 3 – Explore the Dataset
# 
# Display:
# - First five rows
# - Number of rows and columns
# - Missing values in each column

# Write your dataset exploration code here
df.head()
df.shape
df.isnull().sum()

# ## Task 4 – Separate Features and Target
# 
# Create:
# - `X` containing `Experience` and `Performance`
# - `y` containing `Increment`
# 
# Display `X` and `y`.

# Write your code here
X = df[['Experience_Years', 'Performance_Score']]
y = df['Promoted']
print(X)
print(y)

# ## Task 5 – Split the Dataset
# 
# Split the data into:
# - 80% training data
# - 20% testing data
# 
# Use `random_state=42`.
# 
# Store the results in:
# `X_train`, `X_test`, `y_train`, `y_test`.

# Write your train-test split code here
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(x_train)
print(x_test)
print(y_train)
print(y_test)

# ## Task 6 – Create and Train the Model
# 
# 1. Create a Logistic Regression model.
# 2. Train it using the training data.
# 3. Display a success message.

# Create and train your Logistic Regression model
model=LogisticRegression()
model.fit(x_train, y_train)
print("Model trained successfully")

# ## Task 7 – Make Predictions
# 
# Use the trained model to predict the increment results for `X_test`.
# 
# Display:
# - Actual values
# - Predicted values

# Write your prediction code here
model.predict(x_test)
print(y_test)

# ## Task 8 – Evaluate Model Accuracy
# 
# Calculate the accuracy of your model and display it as a percentage.

# Calculate and print model accuracy
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

# ## Task 9 – Display the Confusion Matrix
# 
# Create and display a confusion matrix.
# 
# Use the class labels:
# - No Increment
# - Increment

# Create and display the confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Increment', 'Increment'])
disp.plot()
plt.show()

# ## Task 10 – Predict for a New Employee
# 
# The organization wants to check the prediction for a new employee with:
# 
# - Experience: **5 years**
# - Performance Score: **70**
# 
# Create a DataFrame for this employee and use your trained model to predict the result.
# 
# Display:
# - Increment
# - No Increment

# Create the new employee data and predict the result
new_employee = pd.DataFrame({'Experience_Years': [5], 'Performance_Score': [70]})
prediction = model.predict(new_employee)
if prediction[0] == 1:
    print("Increment")
else:
    print("No Increment")

# # Final Submission Checklist
# 
# Before submitting your notebook, make sure you have:
# 
# - [ ] Imported all required libraries.
# - [ ] Created and displayed the dataset.
# - [ ] Explored the dataset and checked missing values.
# - [ ] Separated features and target.
# - [ ] Split the data into training and testing sets.
# - [ ] Trained a Logistic Regression model.
# - [ ] Generated test predictions.
# - [ ] Calculated model accuracy.
# - [ ] Displayed the confusion matrix.
# - [ ] Predicted the result for the new employee.
# 
# ## Submission
# 
# Submit your completed Google Colab notebook with all code cells executed and outputs visible.
# 
# **Remember:** This is an independent mini-project. Use the Employee Promotion Prediction notebook as a learning reference, but write your own code for this project.
