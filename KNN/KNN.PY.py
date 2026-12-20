# Converted from: fruit_classification(2).ipynb
# Jupyter Notebook -> Python script

# # Student Exercise: Fruit Classification Using KNN
# 
# **Mini Project | 100 Records | Google Colab**
# 
# ## Problem Statement
# A fruit shop wants to automatically classify fruits as **Apple** or **Orange** based on their weight and size.
# 
# Your task is to build a Machine Learning classification model using the **K-Nearest Neighbors (KNN)** algorithm.
# 
# Use the provided dataset: `fruit_classification_100_records.csv`.
# 
# ## Project Requirements
# - Explore and understand the dataset.
# - Perform basic data cleaning and data handling.
# - Prepare the input features and target.
# - Split the dataset into training and testing sets.
# - Scale the features.
# - Train a KNN model.
# - Evaluate the model.
# - Predict the category of a new fruit.
# 
# **Instructions:** Read each task carefully and write your own Python code in the empty code cell below it. Do not copy a completed solution. Run each cell and check the output before moving to the next task.

# ## Dataset Information
# 
# | Column | Description |
# |---|---|
# | `Weight_g` | Fruit weight in grams |
# | `Size_cm` | Fruit size in centimetres |
# | `Fruit` | Target class: Apple or Orange |
# 
# - Total records: 100
# - Input features: 2
# - Target column: 1
# - Classes: Apple and Orange
# 
# ---

# ## Task 1 – Import Required Libraries
# 
# Import the required libraries:
# - Pandas
# - NumPy
# - Matplotlib
# - Seaborn
# - `train_test_split`
# - `StandardScaler`
# - `KNeighborsClassifier`
# - Evaluation metrics: `accuracy_score`, `confusion_matrix`, and `classification_report`
# 
# ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ## Task 2 – Upload and Load the Dataset
# 
# Upload `fruit_classification_100_records.csv` into Google Colab and read it into a DataFrame named `df`.
# 
# Display a message confirming that the dataset has been loaded.
# 
# ---

# Write your code here
df=pd.read_csv("/content/fruit_classification_100_records (4).csv")

# ## Task 3 – Display the Dataset
# 
# Display:
# - First 5 records
# - Last 5 records
# - A random sample of 5 records
# 
# ---

# Write your code here
display(df.head())
display(df.tail())
display(df.sample(5,random_state=42))

# ## Task 4 – Understand the Dataset
# 
# Find and display:
# - Number of rows and columns using `shape`
# - Column names
# - Dataset information using `info()`
# 
# ---

# Write your code here
df.shape
s=df.columns
print(s)
df.info()

# ## Task 5 – Statistical Summary
# 
# Use `describe()` to display the statistical summary of the numerical columns.
# 
# ---

# Write your code here
print(df.describe())

# ## Task 6 – Check Missing Values
# 
# Check missing values:
# - Display missing values in each column.
# - Display the total number of missing values.
# 
# ---

# Write your code here
print(df.isnull().sum())
print(df.isnull().sum().sum())

# ## Task 7 – Check and Remove Duplicate Records
# 
# 1. Count the duplicate records using `duplicated()`.
# 2. Remove duplicate records using `drop_duplicates()`.
# 3. Reset the index.
# 4. Display the dataset shape after cleaning.
# 
# ---

# Write your code here
duplicate_count = df.duplicated().sum()
print("Duplicate records before cleaning:", duplicate_count)

df = df.drop_duplicates()
df.reset_index(drop=True)

print("Duplicate records before cleaning:", df.duplicated().sum())
print("Dataset shape before cleaning:", df.shape)

# ## Task 8 – Handle Missing Values
# 
# Handle missing values:
# - For numerical columns, fill missing values using the median.
# - For categorical columns, fill missing values using the mode.
# - Check again to confirm that missing values have been handled.
# 
# ---

# Write your code here
numeric_columns = df.select_dtypes(include=[np.number]).columns
categorical_columns = df.select_dtypes(include=['object']).columns

for column in numeric_columns:
    df[column].fillna(df[column].median())

for column in categorical_columns:
  if df[column].isnull().any():
    df[column]= df[column].fillna(df[column].mode()[0])

print("Missing values after handling:")
print(df.isnull().sum())

# ## Task 9 – Check Data Types
# 
# 1. Display the data types of all columns.
# 2. If necessary, convert the `Fruit` column to a suitable text data type.
# 3. Display the data types again.
# 
# ---

# Write your code here
print("Data types of all columns:")
print(df.dtypes)

df['Fruit'] = df['Fruit'].astype(str)

print("Data types after conversion:")
print(df.dtypes)

# ## Task 10 – Explore Fruit Categories
# 
# 1. Display the unique fruit categories.
# 2. Count the number of Apple and Orange records using `value_counts()`.
# 
# ---

# Write your code here
print("Fruit categories:",df['Fruit'].unique().tolist())
print("\nNumber of record in each class:")
print(df['Fruit'].value_counts())

# ## Task 11 – Check Values and Outliers
# 
# 1. Find the minimum and maximum weight.
# 2. Find the minimum and maximum size.
# 3. Check for non-positive measurements.
# 4. Use boxplots to visually inspect possible outliers.
# 
# Do not remove an outlier unless you can justify that it is an invalid record.
# 
# ---

# Write your code here
print("minimun weight:",df['Weight_g'].min())
print("maximum weight:",df['Weight_g'].max())

print("\nRows with non-positive measurements:")
display(df[(df['Weight_g'] <= 0) | (df['Size_cm'] <= 0)])

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.boxplot(y=df['Weight_g'])
plt.title("weight - outlier check")

plt.subplot(1, 2, 2)
sns.boxplot(y=df['Size_cm'])
plt.title("size - outlier check")

plt.tight_layout()
plt.show()

# ## Task 12 – Visualize the Dataset
# 
# Create a scatter plot:
# - X-axis: `Weight_g`
# - Y-axis: `Size_cm`
# - Use different colors for Apple and Orange.
# - Add a title, axis labels, and legend.
# 
# ---

# Write your code here

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x='Weight_g',
    y='Size_cm',
    hue='Fruit',
    s=80

)
plt.title("Fruit Weight vs. Size")
plt.xlabel("Weight (g)")
plt.ylabel("Size (cm)")
plt.grid(True)
plt.show()

# ## Task 13 – Separate Features and Target
# 
# Create:
# - `X` containing `Weight_g` and `Size_cm`.
# - `y` containing the `Fruit` column.
# 
# Display the first five rows of both.
# 
# ---

# Write your code here
x= df[['Weight_g','Size_cm']]
y=df['Fruit']
print("features:")
display(x.head())
print("target:")
display(y.head())

# ## Task 14 – Split the Dataset
# 
# Use `train_test_split()` to divide the data:
# - 80% training data
# - 20% testing data
# - `random_state=42`
# - Use `stratify=y`
# 
# Display the number of training and testing records.
# 
# ---

# Write your code here
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
print("training records:",len(x_train))
print("testing records:",len(x_test))

# ## Task 15 – Feature Scaling
# 
# 1. Create a `StandardScaler` object.
# 2. Fit and transform the training features.
# 3. Transform the testing features using the same scaler.
# 4. Store the results in `X_train_scaled` and `X_test_scaled`.
# 
# ---

# Write your code here
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(x_train)
X_test_scaled=scaler.transform(x_test)
print("Feature scaling complete!")

# ## Task 16 – Create and Train the KNN Model
# 
# 1. Create a `KNeighborsClassifier` model.
# 2. Set `n_neighbors=3`.
# 3. Train the model using the scaled training data.
# 4. Display a model-training success message.
# 
# ---

# Write your code here
knn_model=KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled,y_train)
print("Model training complete!")

# ## Task 17 – Predict Test Data
# 
# Use the trained model to predict the fruit categories for `X_test_scaled`.
# 
# Create a DataFrame containing:
# - Actual Fruit
# - Predicted Fruit
# 
# Display the first 10 results.
# 
# ---

# Write your code here

y_pred = knn_model.predict(X_test_scaled)
results = pd.DataFrame({'Actual Fruit': y_test.to_numpy(), 'Predicted Fruit': y_pred})
display(results.head(10))

# ## Task 18 – Evaluate Model Performance
# 
# Calculate and display:
# - Model accuracy
# - Classification report (precision, recall, and F1-score)
# 
# ---

# Write your code here
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ## Task 19 – Confusion Matrix
# 
# Create and display a confusion matrix to compare actual and predicted fruit categories.
# 
# Include suitable class labels and a title.
# 
# ---

cm = confusion_matrix(y_test, y_pred, labels=['Apple', 'Orange'])

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Reds',
    xticklabels=['Apple', 'Orange'],
    yticklabels=['Apple', 'Orange']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("KNN - Confusion Matrix")

plt.show()

# ## Task 20 – Predict a New Fruit
# 
# A fruit shop receives a new fruit with:
# - Weight: 145 grams
# - Size: 6.7 cm
# 
# Create a DataFrame for this fruit, scale it using the existing scaler, and predict whether it is an Apple or Orange.
# 
# Display the input and predicted category.
# 
# ---

# Write your code here
new_fruit=pd.DataFrame({'Weight_g':[145],'Size_cm':[6.7]})
new_fruit_scaled=scaler.transform(new_fruit)
prediction=knn_model.predict(new_fruit_scaled)
print("New Fruit details:")
display(new_fruit)
print("Predicted fruit:",prediction[0])

# # Final Project Checklist
# 
# Before submitting your notebook, confirm that you have completed all tasks.
# 
# - [ ] Imported the required libraries.
# - [ ] Uploaded and loaded the CSV dataset.
# - [ ] Displayed and explored the dataset.
# - [ ] Checked missing values and duplicates.
# - [ ] Handled missing values and checked data types.
# - [ ] Explored fruit categories.
# - [ ] Checked measurements and possible outliers.
# - [ ] Visualized the data.
# - [ ] Separated features and target.
# - [ ] Split the data into training and testing sets.
# - [ ] Scaled the features.
# - [ ] Created and trained the KNN model.
# - [ ] Predicted and evaluated test records.
# - [ ] Created a confusion matrix.
# - [ ] Predicted a new fruit.
# 
# ## Submission Instructions
# 
# Submit your completed Google Colab notebook with:
# - All code cells completed.
# - All code cells executed.
# - Outputs visible.
# - Final predictions and evaluation results displayed.
# 
# **Learning Outcome:** By completing this project, you will practice data exploration, data cleaning, data handling, preprocessing, KNN classification, model evaluation, and prediction.
