# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 18:00:53 2023

@author: zaratejo
"""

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


# Download NLTK resources
import nltk
nltk.download('punkt')  #common words
nltk.download('stopwords') #
nltk.download('wordnet') # #lexical db, synonims

# Assuming you have your data in a DataFrame

path = 'NLP/train.csv'
df = pd.read_csv(path, sep=',', names = ['class', 'title', 'body'])
df=df.iloc[0:100,:]


# Combine 'Title' and 'Body' for simplicity
df['Text'] = df['title'] + ' ' + df['body']


#%%  Custom function

def preprocess_text_custom(list_texts):
    # Tokenize and remove stopwords
    punctuations = ['?', ':', '!', '.', ',', ';', '-', '_', '\\']
    stopwordsCustom = set(['a', 'of', 'in', 'at', 'on', 'the'])  # changed to set

    list_texts = [word_tokenize(text) for text in df['Text']]

    # Flatten the list of lists
    flat_list = [word for sentence in list_texts for word in sentence]

    # Remove punctuations
    flat_list = [word for word in flat_list if word not in punctuations]

    # Remove stopwords
    flat_list = [word for word in flat_list if word not in stopwordsCustom]

    return FreqDist(flat_list)

# Apply preprocessing to the text

df['Features'] = df['Text'].apply(preprocess_text_custom)


#%% Train
# Split the data into training and testing sets
train, test = train_test_split(df, test_size=0.2, random_state=42)

# convert to CountVectorizer  #too much time!
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train['Features'].apply(lambda x: ' '.join(x)))
X_test = vectorizer.transform(test['Features'].apply(lambda x: ' '.join(x)))

# Train various classifiers using Sklearn directly with .fit
classifiers = {
    'Naive Bayes': MultinomialNB().fit(X_train, train['class']),
    'Logistic Regression': LogisticRegression(max_iter=1000).fit(X_train, train['class']),
    'Support Vector Machine': SVC().fit(X_train, train['class']),
    'Random Forest': RandomForestClassifier().fit(X_train, train['class']),
}

#%% predictions
predictions = {}
for name, classifier in classifiers.items():
    predictions[name] = classifier.predict(X_test)

# Evaluate the models
for name, prediction in predictions.items():
    accuracy = accuracy_score(test['class'], prediction)
    classification_report_result = classification_report(test['class'], prediction)

    print(f'{name} Accuracy: {accuracy:.2f}')
    print(f'{name} Classification Report:')
    print(classification_report_result)
    print()