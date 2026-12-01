# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 14:38:14 2023

@author: zaratejo
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

#%% Assuming you have your data in a DataFrame

path = 'train.csv'
df = pd.read_csv(path, sep=',', names = ['class', 'title', 'body'])
df=df.iloc[0:100,:]


#%%
# Combine 'Title' and 'Body' for simplicity
df['Text'] = df['title'] + ' ' + df['body']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df['Text'], df['class'], test_size=0.2, random_state=42)
#%%
# Vectorize the text data
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)
#%%
# Train a Multinomial Naive Bayes classifier
classifier = MultinomialNB()
classifier.fit(X_train_vectorized, y_train)

# Make predictions on the test set
predictions = classifier.predict(X_test_vectorized)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)
classification_report_result = classification_report(y_test, predictions)

print(f'Accuracy: {accuracy:.2f}')
print('Classification Report:')
print(classification_report_result)


#%% Cross Validation



CV = pd.read_csv('train.csv', sep=',', names = ['class', 'title', 'body'])
#df=df_.iloc[0:1000,:]

# Combine 'Title' and 'Body' for simplicity
CV['Text'] = CV['title'] + ' ' + CV['body']

X_CV=CV['Text']
Y_CV=CV['class']

# Vectorize the text data

X_CV_vectorized = vectorizer.transform(X_CV)

# Make predictions on the test set
predictionsCV = classifier.predict(X_CV_vectorized)

# Evaluate the model
accuracyCV = accuracy_score(Y_CV, predictionsCV)
classification_report_resultCV = classification_report(Y_CV, predictionsCV)

print(f'Accuracy: {accuracy:.2f}')
print('Classification Report:')
print(classification_report_resultCV)
