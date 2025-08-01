# importing the libraries
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils import resample
from sklearn.model_selection import train_test_split

# --- 1. Data Loading and Initial Exploration ---
print("--- 1. Loading and Exploring Data ---")
df =pd.read_csv('anemia.csv')
print(df.head())
print("\nDataset Info:")
df.info()
print(f"\nDataset Shape: {df.shape}")
print(f"\nNull values:\n{df.isnull().sum()}")

# --- 2. Exploratory Data Analysis (EDA) and Preprocessing ---
print("\n--- 2. Performing EDA and Preprocessing ---")
results = df['Result'].value_counts()
print(f"Initial class distribution:\n{results}")
results.plot(kind='bar' , color =['blue','green'])
plt.xlabel('Result')
plt.ylabel('frequency')
plt.title('Count of result')
# plt.show() # Commented out to allow script to run non-interactively

# The dataset is imbalanced. We will downsample the majority class (Result=0).
print("\nBalancing dataset via downsampling...")
majorclass = df[df['Result']==0]
minorclass = df[df['Result']==1]

major_downsample = resample(majorclass, replace=False, n_samples=len(minorclass), random_state=42)

df = pd.concat([major_downsample, minorclass])
print(f"New class distribution:\n{df['Result'].value_counts()}")

print("\nDataset description after downsampling:")
print(df.describe())

output = df['Gender'].value_counts()
output.plot(kind='bar', color=['orange', 'green'])
plt.xlabel('Gender')
plt.ylabel('Frequency')
plt.title('Gender count')
# plt.show() # Commented out to allow script to run non-interactively

sns.displot(df['Hemoglobin'], kde = True)
plt.title('Hemoglobin Distribution')
plt.xlabel('Hemoglobin')
# plt.show() # Commented out to allow script to run non-interactively

plt.figure(figsize=(6, 6))
ax = sns.barplot(y=df['Hemoglobin'], x=df['Gender'], hue=df['Result'], errorbar=None)
# Set X-axis label correctly
ax.set_xlabel('Gender')
# Add bar labels for each group
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")
plt.title("Mean Hemoglobin by Gender and Result")
plt.tight_layout()
# plt.show() # Commented out to allow script to run non-interactively

sns.pairplot(df)
# plt.show() # Commented out to allow script to run non-interactively

corr = df.corr(numeric_only=True)
# Plot heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(data=corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
# plt.show() # Commented out to allow script to run non-interactively

# --- 3. Feature and Target Split ---
x = df.drop('Result', axis=1)
y = df['Result']

# --- 4. Train-Test Split ---
print("\n--- 4. Splitting Data into Training and Testing Sets ---")
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=20)
print(f"x_train shape: {x_train.shape}")
print(f"x_test shape: {x_test.shape}")

# --- 5. Model Training and Evaluation ---
print("\n--- 5. Training and Evaluating Models ---")

# a) Logistic Regression
logistic_regression = LogisticRegression()
logistic_regression.fit(x_train, y_train)
y_pred = logistic_regression.predict(x_test)

acc_lr = accuracy_score(y_test, y_pred)
c_lr = classification_report(y_test,y_pred)
print("\nAccuracy Score (Logistic Regression): " , acc_lr)
print("Classification Report (Logistic Regression):\n", c_lr)

# b) Random Forest
random_forest = RandomForestClassifier()
random_forest.fit(x_train, y_train)
y_pred = random_forest.predict(x_test)

acc_rf = accuracy_score(y_test, y_pred)
c_rf = classification_report(y_test,y_pred)
print('\nAccuracy Score (Random Forest): ' , acc_rf)
print("Classification Report (Random Forest):\n", c_rf)

# c) Gaussian Naive Bayes
NB = GaussianNB()
NB.fit(x_train, y_train)
y_pred = NB.predict(x_test)

acc_nb = accuracy_score(y_test, y_pred)
c_nb = classification_report(y_test,y_pred)
print('\nAccuracy Score (Gaussian NB): ' , acc_nb)
print("Classification Report (Gaussian NB):\n", c_nb)

# d) Support Vector Machine
support_vector = SVC()
support_vector.fit(x_train, y_train)
y_pred = support_vector.predict(x_test)

acc_sv = accuracy_score(y_test, y_pred)
c_svc = classification_report(y_test,y_pred)
print('\nAccuracy Score (SVM): ' , acc_sv)
print("Classification Report (SVM):\n", c_svc)

# e) Gradient Boosting Classifier (Final Model)
GBC = GradientBoostingClassifier()
GBC.fit(x_train, y_train)
y_pred = GBC.predict(x_test)

acc_gbc = accuracy_score(y_test, y_pred)
c_gbc = classification_report(y_test,y_pred)
print('\nAccuracy Score (Gradient Boosting): ' , acc_gbc)
print("Classification Report (Gradient Boosting):\n", c_gbc)

# --- 6. Save the Final Model ---
print("\n--- 6. Saving the Final Model ---")
print("Saving the Gradient Boosting Classifier model to model.pkl...")
pickle.dump(GBC, open('model.pkl', 'wb'))
print("Model saved successfully!")

# --- 7. Example Prediction (for verification) ---
# Example input values
input_data = pd.DataFrame([{
    'Gender': 0,
    'Hemoglobin': 11.2,
    'MCH': 28.5,
    'MCHC': 32.1,
    'MCV': 82.0
}])

print("\n--- 7. Running an Example Prediction ---")
# Make prediction
prediction = GBC.predict(input_data)

# Output result
if prediction[0] == 0:
    print("Example Result: You don't have Any Anemia Disease")
elif prediction[0] == 1:
    print("Example Result: You have Anemia Disease")
