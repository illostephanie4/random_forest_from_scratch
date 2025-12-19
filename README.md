# Random Forest Classifier from Scratch (Python)

## Overview

This projects implements a **Random Forest classifier entirely from scratch using pure Python**, without relying on machine learning libraries such as scikit-learn.
The focus is on understanding and implementing the core mechanics of ensemble learning rather than using
black-box abstractions.

The model is built by combining multiple independently trained decision trees and aggregating their
predictions to improve robustness and generalization.

## Key Concepts Implemented
* Bootstrapped sampling (bagging)
* Feature sub-sampling at each split
* Independent decision tree training
* Majority voting across trees
* Modular, reusable model design
 
## How the Model Works
1. Multiple bootstrap samples are drawn from the training data
2. A decision tree is trained on each sample
3. At each split, a random subset of features is considered
4. Predictions from all trees are aggregated using majority vote

The ensemble approach reduces variance and improves generalization compared to a single decision tree


## Example usage
```python
from random_forest import RandomForest

rf = RandomForest(n_trees = 100,
                  max_depth = 5)
rf.fit(x_train, y_train)

predictions = rf.predict(X_test)
```

## Why This Project Matters
This project demonstrates:
* Strong understanding of ensemble learning fundamentals
* Ability to implement ML algorithms from first principles
* Clean code organization suitable for production workflows
* Algorithmic thinking beyond library usage

It is especially relevant for **ML Engineering, Machine Learning and Data Science roles.**

## Future Improvements
* Out-of-bag (OOB) error estimation
* Feature Importance calculation
* Parallel tree training
* Support for regression trees



## Author
**Stephanie**

Data Science | ML Engineering




