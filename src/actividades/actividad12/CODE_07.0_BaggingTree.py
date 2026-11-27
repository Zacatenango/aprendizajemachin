# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor

#%% Data generation
rng = np.random.RandomState(0)
X = 5*rng.rand(100,1)
Y = np.ravel(3*X+2)
Yrnd = Y + 3*(0.5-rng.rand(X.shape[0]))
Yrnd[::20] += 50*(0.5-rng.rand(X.shape[0]//20))
Yrnd = np.sin(X).ravel()


# Add noise to targets

Yrnd = Yrnd + 3 * (0.5 - rng.rand(X.shape[0]))


X_plot = np.linspace(-1,6,400)[:,None]

plt.figure(figsize=(8,8))
plt.scatter(X,Yrnd,c='r',label='data-noise')
plt.xlabel('x_p1')
plt.ylabel('y')
plt.show()

#%% Build and train of a bagged trees
tree=DecisionTreeRegressor(max_depth=10)

model = BaggingRegressor(estimator=tree,
                          n_estimators=300,
                          random_state=0,
                          max_samples=.7,
                          oob_score=False,
                          verbose=False)
model = model.fit(X,Yrnd) # prediction with bagged tree
Y_plot = model.predict(X_plot)

print('R2 = %0.4f'%model.score(X,Yrnd))

plt.figure(figsize=(8,8))
plt.scatter(X,Yrnd,c='r',label='data-noise')
plt.plot(X_plot,Y_plot,c='g',label='prediction')
plt.xlabel('x_p1')
plt.ylabel('y')
plt.legend()
plt.grid()
plt.show()

#%% Attributes of the model bag
#model.base_estimator_ # Base estimator: Base configuration of each model
model.estimator # Base estimator: Base configuration of each model
model.estimators_ # list of individual models created in each iteration
model.estimator_params # extracting the configurable parameters of each estimator
R2 = model.score(X,Yrnd) # Fit metrics of the models
#model.oob_score_ # Out-of-bag data score

#%% Estimate for each tree in the bag
plt.figure(figsize=(8,8))
plt.scatter(X,Yrnd,c='r',label='data-noise')
plt.plot(X_plot,model.estimators_[0].predict(X_plot),label='estimation 0')
plt.plot(X_plot,model.estimators_[1].predict(X_plot),label='estimation 1')
plt.plot(X_plot,model.estimators_[2].predict(X_plot),label='estimation 2')
plt.xlabel('x_p1')
plt.ylabel('y')
plt.legend()
plt.grid()
plt.show()

#%% Obtain the individual r2 score
r2_individual_score = np.zeros(len(model.estimators_))
for k in range(len(model.estimators_)):
    r2_individual_score[k] = model.estimators_[k].score(X,Yrnd)

plt.figure(figsize=(8,8))
plt.bar(np.arange(len(model.estimators_)),r2_individual_score)
plt.hlines(R2,0,len(model.estimators_), colors='r')
plt.xlabel('# model')
plt.ylabel('R_2')
plt.legend()
plt.grid()
plt.show()

#%% View the decision tree
from sklearn import tree
tree.plot_tree(model.estimators_[0])

#%% Export the decision tree
# import graphviz
# for k in np.arange(3):
#     dot_data = tree.export_graphviz(model.estimators_[k], out_file=None)
#     graph = graphviz.Source(dot_data)
#     graph.render("bagged_tree%d"%k)

#%% Save the created model
# import pickle
# # Save the model for later
# pickle.dump(model,open('model.sav','wb'))

# # recover the saved model
# model = pickle.load(open('model.sav','rb'))


