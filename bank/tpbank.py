import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from google.colab import files
uploaded = files.upload()

df = pd.read_csv('BankChurners (1).csv')
df.head()

df.shape

df.dtypes

df.isnull().sum()

df.describe()

print(df['Attrition_Flag'].value_counts()) #we understand that the dataset we work on is for see the costumers that leave and stay, so know we will see the numbers between this two cate.

"""In result it give us one cate bigger too much than the other so the dataset is unbalanced"""

sns.countplot(x='Attrition_Flag', data=df)
plt.title('Customer Churn Distribution')
plt.show()

"""we drop the column CLIENTNUM bc it act like id only."""

df = df.drop(columns=['CLIENTNUM'])

df.isnull().sum()

plt.figure(figsize=(15,12))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

plt.figure(figsize=(10,6))
sns.histplot(df['Credit_Limit'], bins=30, kde=True)
plt.title('Credit Limit Distribution')
plt.show()
#not good becuase of the sudden increase in the end of the graph

plt.figure(figsize=(10,6))
sns.countplot(x='Income_Category', hue='Attrition_Flag', data=df)
plt.title('Income Category vs Churn')
plt.xticks(rotation=45)
plt.show()
#i didn't get any indicator or a sign for the income is the reason

plt.figure(figsize=(10,6))
sns.boxplot(x='Attrition_Flag', y='Total_Trans_Ct', data=df)
plt.title('Transaction Count vs Churn')
plt.show()

#Low transactions = Warning signal that churn may happen soon.
#High transactions = Good signal of a satisfied, loyal customer.

plt.figure(figsize=(10,6))
sns.boxplot(x='Attrition_Flag', y='Contacts_Count_12_mon', data=df)
plt.title('Contacts with Bank vs Churn')
plt.show()
#Higher contacts = Higher chance of leaving.

features = ['Total_Trans_Ct', 'Contacts_Count_12_mon', 'Attrition_Flag']
df_selected = df[features]

df_selected['Attrition_Flag'] = df_selected['Attrition_Flag'].map({
    'Existing Customer': 0,
    'Attrited Customer': 1
})

df_selected.head()

print(df_selected.groupby('Attrition_Flag')['Total_Trans_Ct'].mean())

print(df_selected[['Total_Trans_Ct', 'Contacts_Count_12_mon', 'Attrition_Flag']].corr())

X = df_selected[['Total_Trans_Ct', 'Contacts_Count_12_mon']]
y = df_selected['Attrition_Flag']

"""Without outliers we stock the data in var df_selected_no_outliers"""

Q1 = df_selected['Total_Trans_Ct'].quantile(0.25)
Q3 = df_selected['Total_Trans_Ct'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# THIS creates df_selected_no_outliers
df_selected_no_outliers = df_selected[
    (df_selected['Total_Trans_Ct'] >= lower_bound) &
    (df_selected['Total_Trans_Ct'] <= upper_bound)
]

from sklearn.model_selection import train_test_split

X = df_selected_no_outliers[['Total_Trans_Ct', 'Contacts_Count_12_mon']]
y = df_selected_no_outliers['Attrition_Flag']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred)*100)

"""with outliers

"""

from sklearn.model_selection import train_test_split

# Use df_selected WITH outliers
X = df_selected[['Total_Trans_Ct', 'Contacts_Count_12_mon']]
y = df_selected['Attrition_Flag']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred)*100)

