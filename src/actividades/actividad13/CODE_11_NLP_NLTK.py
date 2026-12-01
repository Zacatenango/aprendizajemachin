# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 14:38:14 2023

@author: zaratejo
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from nltk.classify import NaiveBayesClassifier
from nltk.tokenize import regexp_tokenize

from nltk.classify import SklearnClassifier


import nltk
nltk.download('punkt')  #common words
nltk.download('stopwords') #
nltk.download('wordnet') # #lexical db, synonims

#%%
# import data

path = 'NLP/train.csv'
df = pd.read_csv(path, sep=',', names = ['class', 'title', 'body'])
df=df.iloc[0:100,:]
# Combine 'Title' and 'Body' for simplicity
df['Text'] = df['title'] + ' ' + df['body']

#%% pre processing functions
def preprocess_text(list_texts):
    # Tokenize and remove stopwords
    stop_words = set(stopwords.words('english'))

    words = word_tokenize(list_texts)
    words = [word.lower() for word in words if word.isalpha() and word.lower() not in stop_words]
    return FreqDist(words)

# Apply preprocessing to the text
df['Features'] = df['Text'].apply(preprocess_text)

#%% Train
# Split the data into training and testing sets
train, test = train_test_split(df, test_size=0.2, random_state=42)

# NLTK uses  Sklearn Classifier
classifiers = {
    'Naive Bayes': SklearnClassifier(MultinomialNB()).train(list(zip(train['Features'], train['class']))),
    'Logistic Regression': SklearnClassifier(LogisticRegression(max_iter=1000)).train(list(zip(train['Features'], train['class']))),
   'Support Vector Machine': SklearnClassifier(SVC()).train(list(zip(train['Features'], train['class']))),
    'Random Forest': SklearnClassifier(RandomForestClassifier()).train(list(zip(train['Features'], train['class']))),
}

#%% Predictions
predictions = {}
for name, classifier in classifiers.items():
    predictions[name] = classifier.classify_many(test['Features'])

# Evaluate the models
for name, prediction in predictions.items():
    accuracy = accuracy_score(test['class'], prediction)
    classification_report_result = classification_report(test['class'], prediction)

    print(f'{name} Accuracy: {accuracy:.2f}')
    print(f'{name} Classification Report:')
    print(classification_report_result)
    print()


#%%