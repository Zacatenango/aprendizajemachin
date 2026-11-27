# -*- coding: utf-8 -*-
"""
@author: RIEMANNRUIZ
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn import datasets
from sklearn.metrics import (accuracy_score,precision_score,recall_score)

#%% Import the dataset
iris = datasets.load_iris()
X = iris.data
Y = iris.target

plt.scatter(X[:,0],X[:,1], c=Y, s=10, cmap=plt.cm.rainbow,zorder=2)
plt.xlabel('x_p1')
plt.ylabel('x_p2')
plt.grid()
plt.tight_layout()
plt.show()

#%% Construction and training of the model bag
# Setting the base estimator for the classification
base_estimator = DecisionTreeClassifier(criterion='gini',
                                        splitter='best',
                                        max_depth=5)

# Tree bag construction
modelo = BaggingClassifier(estimator=base_estimator,
                          n_estimators=25,
                          max_samples=0.7,
                          oob_score=False,
                          verbose=0)
modelo = modelo.fit(X[:,0:2],Y) # prediction with the bag of models

Yhat = modelo.predict(X[:,0:2])
Yhat_prob = modelo.predict_proba(X[:,0:2])
#Yhat = modelo.predict(X[:,0:2])

#%% Model evaluation
accu = accuracy_score(Y,Yhat)
prec = precision_score(Y,Yhat,average='weighted')
reca = recall_score(Y,Yhat,average='weighted')
print('Accuracy\t Precision\t Recall\n %0.3f\t\t %0.3f\t\t %0.3f'%(accu,prec,reca))

#%% Attributes of the model bag
modelo.estimator # Base estimator: Base configuration of each model
modelo.estimators_ # list of individual models created in each iteration
modelo.estimator_params # extraction of the configurable parameters of each estimator
score = modelo.score(X[:,0:2],Y)

#%% View the decision tree
from sklearn import tree
tree.plot_tree(modelo.estimators_[0])
plt.show()

#%% Export the decision tree
# import graphviz
# for k in np.arange(3):
#     dot_data = tree.export_graphviz(modelo.estimators_[k], out_file=None)
#     graph = graphviz.Source(dot_data)
#     graph.render("BagginTreeClass%d"%k)

#%% Save the created model
# import pickle
# # Save the model for later
# pickle.dump(modelo,open('modelo.sav','wb'))

# # Read saved model
# modelo = pickle.load(open('modelo.sav','rb'))

#%% Draw the decision boundary
numpoints = 100 
xtmp,ytmp = np.meshgrid(np.linspace(np.min(X[:,0]),np.max(X[:,0]),numpoints),np.linspace(np.min(X[:,1]),np.max(X[:,1]),numpoints))
xx = np.c_[xtmp.ravel(),ytmp.ravel()]
yy = np.round(modelo.estimators_[0].predict(xx))
# yy = np.round(modelo.estimators_[1].predict(xx))
# yy = np.round(modelo.estimators_[2].predict(xx))
# yy = np.round(modelo.predict(xx))

plt.scatter(X[:,0],X[:,1], c=Y, s=10,zorder=2)
plt.contourf(xtmp,ytmp,yy.reshape(xtmp.shape),cmap=plt.cm.rainbow,alpha=0.5)
plt.xlabel('x_p1')
plt.ylabel('x_p2')
plt.grid()
plt.tight_layout()
plt.show()
