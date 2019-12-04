
In this blog post, I outline the process that brought us to a machine learning algorithm for learning-to-rank (LeToR) problems.

As we’ve described in our [previous post](https://github.com/jlin-vt/expedia2013/wiki/Learning-Personalized-Hotel-Searches-(1)), users' booking decisions for hotels online are influenced by multiple factors. Developing machine learning model that personalizes hotel search would potentially promote conversion rates for Expedia. In this work, we consider a point-wise LeToR algorithm that provides a list of hotels ranked by the highest likelihood of user purchase (alternatives include pairwise and listwise approaches[1]).

## Overview
Our system has three parts:  data infrastructure, feature preprocessing and model ensembling.  The data infrastructure is simply based on [pandas](https://pandas.pydata.org/). In industry, however, data warehouse is usually very complex. A mature data pipeline includes data ingestion ([Kafka](https://kafka.apache.org/)), data storage ([HDFS](https://hortonworks.com/apache/hdfs/)), data processing ([Spark](https://spark.apache.org/)) and data querying ([Hive](https://hive.apache.org/))[9]. We mainly explore three models: logistic regression, gradient boosting decision tree, factorization machines. Finally, we use an ensemble technique by combining all different results on the validation set.

## Preprocessing and Feature Engineering
### Distribution of Training and Testing Data
It is assumed the training and testing data come from the same distribution, not only for p(y) but also for p(x, y). The difference between training data and testing data could lead to failure prediction, a problem referred to as "covariate shift adaption". To ensure consistency, we "fill" training data with testing data and preprocess them together[10].

### Class Imbalance
This Expedia data has about a 4% click-through rate (click) and a 2% conversion rate (booking). Thus this challenge can be viewed as a classification problem with imbalanced data since almost 96% of the search results are neither clicked nor booked. To tackle this, we work on the downsampled dataset and consider different evaluation metrics like precision, recall of F1, as accuracy might be misleading for imbalanced training data.

### Categorical Data
It is common to see a feature with high cardinality. In our case, the feature `prop_country_id` (the ID of the country the hotel is located in), with many distinct values. This poses a huge burden for computation, as many tools can only handle a certain amount of levels. The typical solutions are:

* One-hot encoding a subset of the unique feature values.
* Grouping categories into higher-level ones.

### Missing Data
Ways of dealing with missing data depend on whether the data is not missing at random (MCAR, MAR or MNAR). One can:

* Simply remove the samples with missing values, if the proportion of missing values is low.
* Impute missing data with some statistics (e.g. mean/median) or based some models.
* Introduce a dummy variable to indicate its availability.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/missing.png" width="75%" height="75%"/></p>
  
### Outliers
Ways of dealing with outliers depend on its validity. Outliers may distort predictions and affect the accuracy of the model, as some models are rather sensitive. In this study, we transform outliers to reduce the impact by truncating top and bottom percentiles.

### Feature Scaling
Though some algorithms such as logistic regression might not be sensitive to the scaling of input data, we decide to standardize the range of features to ensure no features will affect the outcome. The relevant methods include rescaling, mean normalization, standardization and scaling to unit length[7].

### Feature Selection
We end up over 60 features. To simplify the training model process, we select a subset of relevant features based on the following strategies[8]:

1. **Filter method**: computes the mutual information (e.g. information gain) between outcome y and features x. However, it tends to select redundant variables because they do not consider the relationships between variables.
2. **Wrapper method**: evaluates every possible subset of features based on the criterion like AIC or BIC. This is
a huge computational obstacle for large datasets.
3. **Embedded method**: poses an L1 norm in the loss function.

## Modeling

### Models
#### Logistic Regression (LR)
As a model for binary classification, logistic regression would be an easy model to start with. Logistic regression has the advantage of providing a probabilistic explanation, but it requires data linearly separable. To model nonlinear effects, we need to do some transformations (e.g. polynomial transformation or logarithmic transformation). However, doing transformations for hundreds of features is not easy work and these arbitrary transformations are not guaranteed to have good qualities.

<div align="center">
    <a href="https://www.codecogs.com/eqnedit.php?latex=\hat{y}_{w}\left(&space;x\right)&space;=p(y=1|x;w)&space;=\frac{1}{1&plus;e^{-wx}}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\hat{y}_{w}\left(&space;x\right)&space;=p(y=1|x;w)&space;=\frac{1}{1&plus;e^{-wx}}" title="\hat{y}_{w}\left( x\right) =p(y=1|x;w) =\frac{1}{1+e^{-wx}}" /></a>
</div>


#### Gradient Boosting Decision Tree (GBDT)
Gradient boosting is another classifier that produces a prediction model in the form of an ensemble of weak prediction models, typically decision trees and builds the model in a boosting fashion[2].

Compared to LR, GBDT is more efficient with the following advantages:

* Distribution free.
* Able to model nonlinear effects.
* Faster training speed.
* Robust to overfitting.

GBDT is much faster because its complexity only relies on the number of decision trees and the depth of each tree. On the other hand, if we consider interaction effects, LR requires in <a href="https://www.codecogs.com/eqnedit.php?latex=(O(n^2)" target="_blank"><img src="https://latex.codecogs.com/gif.latex?(O(n^2)" title="(O(n^2)" /></a>).

Some large companies are using the ideas of "GBDT + LR". Facebook published a work in 2014 to merge GBDT and LR for click-through rate (CTR) prediction where GBDT is used for feature transformation while the LR uses the transformed data for prediction[3]. Like LR, GBDT is proceeded easily by existing tools (e.g. LightGBM by Microsoft[4]).

#### Factorization Machines (FM)
To model nonlinear effects, a better approach would be factorization machines, a method that learns the feature higher order interactions in a latent space. A second order FM model looks like

<div align="center">
    <a href="https://www.codecogs.com/eqnedit.php?latex=\hat{y}\left(&space;x\right)&space;=&space;w_{0}&space;&plus;&space;\sum&space;^{n}&space;_{i=i}w&space;_{i}x&space;_{i}&space;&plus;&space;\sum&space;^{n}&space;_{i=1}&space;\sum&space;^{n}&space;_{j=i&plus;1}&space;\<v&space;_{i},v&space;_{j}&space;\>&space;x&space;_{i}&space;x&space;_{j}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?\hat{y}\left(&space;x\right)&space;=&space;w_{0}&space;&plus;&space;\sum&space;^{n}&space;_{i=i}w&space;_{i}x&space;_{i}&space;&plus;&space;\sum&space;^{n}&space;_{i=1}&space;\sum&space;^{n}&space;_{j=i&plus;1}&space;\<v&space;_{i},v&space;_{j}&space;\>&space;x&space;_{i}&space;x&space;_{j}" title="\hat{y}\left( x\right) = w_{0} + \sum ^{n} _{i=i}w _{i}x _{i} + \sum ^{n} _{i=1} \sum ^{n} _{j=i+1} \<v _{i},v _{j} \> x _{i} x _{j}" /></a>
</div>

where the first two terms on the right-hand side are basically the logistic regression model, and the last term models the interactions by computing inner-product of two latent vectors <a href="https://www.codecogs.com/eqnedit.php?latex=v_i,&space;v_j" target="_blank"><img src="https://latex.codecogs.com/gif.latex?v_i,&space;v_j" title="v_i, v_j" /></a> associated with each feature. By adding latent vectors, FM dramatically reduces the complexity to <a href="https://www.codecogs.com/eqnedit.php?latex=O(n)" target="_blank"><img src="https://latex.codecogs.com/gif.latex?O(n)" title="O(n)" /></a> and also allows parameter estimation under very sparse data[5].

### Optimization
For optimization algorithm, we mainly use limited-memory BFGS (L-BFGS), stochastic gradient descent (SGD)
and follow-the-regularized-leader (FTRL). L-BFGS turns out to be very similar to SGD while FTRL outperforms the other two algorithms. This is because FTRL poses an L1 norm and thus results in sparse features. However, FTRL depends on initial values.

## Evaluation
The effectiveness of this web search engine algorithms is evaluated by Normalized discounted cumulative gain (nDCG). The DCG is defined as

<div align="center">
    <a href="https://www.codecogs.com/eqnedit.php?latex=DCG_{k}&space;=&space;\sum&space;^{k}&space;_{i=1}&space;\frac{z^{rel_i}-1}{\log_2\left(i&plus;1\right)}" target="_blank"><img src="https://latex.codecogs.com/gif.latex?DCG_{k}&space;=&space;\sum&space;^{k}&space;_{i=1}&space;\frac{z^{rel_i}-1}{\log_2\left(i&plus;1\right)}" title="DCG_{k} = \sum ^{k} _{i=1} \frac{z^{rel_i}-1}{\log_2\left(i+1\right)}" /></a>
</div>

where <a href="https://www.codecogs.com/eqnedit.php?latex=rel_i" target="_blank"><img src="https://latex.codecogs.com/gif.latex?rel_i" title="rel_i" /></a>  =

* 5: if the user purchased a room at this hotel
* 1: if the user clicked through to see more information on this hotel
* 0: if the user neither clicked on this hotel nor purchased a room at this hotel

To normalize DCG values, an ideal ordering for the given query (iDCG) is needed. Then nDCG = DCG/iDCG.

## Wrap up
This model is able to score 0.51 nDCG on the validation set (the randomness might make it somewhat different). For practice, we have to run [A/B testing](https://github.com/jlin-vt/BayesianTest/blob/master/README.md) to evaluate the performance of the model online. The code for this post is provided my [Github](https://github.com/jlin-vt/expedia2013).

## References
1. [Learning to Rank for Information Retrieval](http://wwwconference.org/www2009/pdf/T7A-LEARNING%20TO%20RANK%20TUTORIAL.pdf)
2. [Greedy function approximation: a gradient boosting machine](https://statweb.stanford.edu/~jhf/ftp/trebst.pdf)
3. [Practical Lessons from Predicting Clicks on Ads at Facebook](http://quinonero.net/Publications/predicting-clicks-facebook.pdf)
4. [LightGBM, Light Gradient Boosting Machine](https://github.com/Microsoft/LightGBM)
5. [Factorization Machines](https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf)
6. [Business Applications of Predictive Modeling at Scale](https://dl.acm.org/citation.cfm?id=2945388&dl=ACM&coll=DL&CFID=1018811340&CFTOKEN=77565603)
7. [Feature scaling](https://en.wikipedia.org/wiki/Feature_scaling)
8. [Feature selection](https://en.wikipedia.org/wiki/Feature_selection#Main_principles)
9. [What does the Data Platform team do at Quora?](https://www.quora.com/What-does-the-Data-Platform-team-do-at-Quora)
10. [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall)
