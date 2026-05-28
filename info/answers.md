# Machine Learning Answers

## 1. Types of ML Problems

### Supervised:
- **Classification** (e.g., spam detection)  
  *Data:* Labeled examples (features, class labels)  
  *Cost:* Cross-entropy, hinge loss  

Cross-entropy: $L_{\text{CE}}=-\sum _{i=1}^{N}y_{i}\log (\^{p}_{i})$   
Where     
$y_i$ - a binary indicator that the class is $i$    
$p_i$ - probability of class $i$     
Logic: maximizing the underlying likelihood function, i.e. the probability of the specific entry to be correctly classified is maximum    

Hinge Loss: $L_{\text{Hinge}}(y,\mathbf{s})=\max \left(0,1-(s_{y}-\max _{i\ne y}s_{i})\right)$    
Where     
$\mathbf{s}$ - a vector of raw classification scores for each class (more positive => more confident in that class, more negative => definitely not that class)   
$s_y$ - score for the correct class   
$\max_{i\ne y}s_i$ - max score among all incorrect classes   
Logic: achieve margin at least 1 between a score of the correct class and the maximum score among incorrect classses

- **Regression** (e.g., house price prediction)  
  *Data:* Labeled examples (features, continuous target)  
  *Cost:* Mean Squared Error (MSE) ($L(Y, \^{Y}) = \frac{1}{2N} \| Y - \^{Y} \|_2^2$)

### Unsupervised:
- **Clustering** (e.g., customer segmentation)  
  *Data:* Unlabeled feature vectors  
  *Cost:* Within-cluster sum of squares from the center (can use K-means algorithms)    



- **Dimensionality Reduction** (e.g., PCA - Principal Component Analysis)     
  *Data:* High-dimensional feature vectors  
  *Cost:* Reconstruction error  

The reconstruction error in PCA is a measure of the information lost when the original high-dimensional data is projected onto a lower-dimensional subspace and then "reconstructed" back into the original space.    

$\text{Reconstruction\ Error}=\frac{1}{N}\sum _{i=1}^{N}\|\mathbf{x}_{i}-\^{\mathbf{x}}_{i}\|_{2}^{2}$

## 2. Gradient Descent

**Gradient Descent:** Iterative optimization algorithm minimizing a function by moving in direction of negative gradient.

$w^{(t)} = w^{(t-1)} - \eta_t \nabla Q(w^{(t-1)})$    
$\eta_t$ — learning rate    
$Q(Y, a_w(X)) = Q(w | X, Y)$ - loss function   

For MSE:    
$Q(w)=\frac{1}{2N}(Y-Xw)^{\top}(Y-Xw)$

$$
\begin{aligned}\nabla Q(w)&=\frac{1}{2N}\nabla [(Y-Xw)^{\top }(Y-Xw)]\\ &=\frac{1}{2N}[-2X^{\top }(Y-Xw)]\\ &=-\frac{1}{N}X^{\top }(Y-Xw)\\ &=\frac{1}{N}X^{\top }(Xw-Y)\end{aligned}
$$

Optimal solution (if not using Gradient):   

$w = (X^\top X)^{-1} X^\top Y$

Might not exist if $(X^\top X) ^ {-1}$ doesn't exist, i.e. two features are correlated with each other

**Stochastic Gradient Descent (SGD):** Uses only some examples to compute a gradient 

sample - a random batch of entries from the train sample    

$w^{(t)} = w^{(t-1)} - \eta_t \nabla Q(Y[sample], a_{w^(t - 1)}(X[sample]))$  

## 3. Closed Form Linear Regression Problems

$w = (X^\top X)^{-1} X^\top Y$

**Problems:**
- Computational complexity O(n³) for matrix inversion
- Memory limitations for large datasets
- Singular/near-singular matrices, because of that we have no unique solution (infinite solutions), and small changes in $X$ cause huge changes in $w$    

When $X^\top X$ is singular ($det(X^\top X) = 0$), it is not invertible or numerically unstable to invert. This happens when:

1. Perfect multicollinearity → Columns of $X$ are linearly dependent.
2. More features than samples $(p > n)$, then $X^\top X$ is not full rank.

It causes no unique solution 

**Solutions:** Use iterative methods (SGD) or regularization.   

Regularization:   

$L(w) = \|y - Xw\|_2^2 + \lambda\|w\|_2^2$    

Then    

$w = (X^\top X + \lambda E)^{-1} X^\top Y$    
Now all eigenvalues of $X^\top X + \lambda E$ are positive, which means it is positive definite and is invertible   

## 4. Overfitting & Underfitting

**Overfitting:** Model learns training noise (low bias), poor generalization.  
**Underfitting:** Model too simple (low variance), fails to capture patterns.  

**Detection:** 
- High training accuracy, low validation accuracy → overfitting
- Low training accuracy → underfitting

## 5. Cross-Validation

**K-fold CV:** Data split into K folds, train on K-1, test on 1, rotate.  
**LOO-CV:** K = n (leave one sample out each time).

## 6. Accuracy Limitations

$Accuracy = \frac{TP + TN}{TP + FP + FP + TN}$    

**When bad:** Imbalanced classes.  
**Alternatives:** Precision, recall, F1-score, AUC-ROC.

## 7. ROC & PR Curves 

**ROC:** TPR vs FPR, shows trade-off at various thresholds.  
ROC-AUC (Area Under Curve) shows the percentage of the pairs that were placed correctly     
**PR:** Precision vs recall, better for imbalanced data.

## 8. Linear Classifier (General Category)    

**Definition:** $f(x) = w^Tx + b$   
**Objective:** Minimize Loss function   
**Loss functions:** Hinge, logistic, squared hinge    
Hinge Loss: $L_{\text{Hinge}}(y_i,x_i)=\max \left(0,1-y_i f(x_i)\right)$    
Logistic Loss: $L_{\text{Logistic}}(y,\^{p}(x))=-\left(y\log (\^{p})+(1-y)\log (1-\^{p})\right)$   
**Regularization:**
- L1: λ||w||₁ (sparse solutions, likely makes the coefficients zero)
- L2: λ||w||₂² (small weights)

## 9. Logistic Regression (Specific Linear Classifier that uses non-linear sigmoid function to calculate probability of class 1 and use it in a Loss function)     

**Model:** $p(x) = \sigma{(w^Tx + b)}$, where $\sigma(t) = \frac{1}{1 + e^{-t}}$        
**Objective:** Minimize $L_{\text{Logistic}}(y,\^{p})=-\left(y\log (\^{p})+(1-y)\log (1-\^{p})\right)$   
**SGD step:** $w^{(t)} = w^{(t-1)} - \eta_t \frac{1}{K}\sum_{i = 1}^{K}(\^{p_i} - y_i) x_i$    



## 10. Support Vector Machine (Specific Linear Classifier that uses margin in the Loss function)    

**Model:** $f(x) = w^Tx + b$     
**Objective:**    
$\text{maximize } M$   
$\text{subject to } \|w\|_2^2 = 1$    
$y_i(w^Tx_i + b) >= M \ \ \ \forall i = 1, ..., n$    


**SGD step:** 

Case A: If $1-y_{i}s_{i}>0$ (i.e., the prediction is wrong or too close to the boundary):   
$w^{(t)} = w^{(t-1)} - \eta_t y_i x_i$          

Case B: If $1-y_{i}s_{i}>0$ (margin met)    
$w^{(t)} = w^{(t-1)}$     

## 11. Kernel Trick   

Map data to higher-dimensional space without explicit computation using kernel functions $K(x_i, x_j)$.   

Idea: Desicion boundry is SVM relies only on the dot product $x_i^T x_j$    

So we can replace it with $K(x_i, x_j)$, which is equal to the dot product of vectors $x_i, x_j$ in a higher-dimension space 

Example:  
Polynominal Kernel with Degree $d$: $K(x_i, x_j) = (x_i^Tx_j + c) ^ d$

## 12. Support Vector

Support Vector - any vector $\vec{AB}$ that is perpendicular to a hyperplane $\alpha = w^Tx + b$ where      
$A$ - the point on the decion boudary (it means that $\rho{(A, \alpha)} = M$)    
$B$ - the point on the hyperplane $\alpha$       




## 13. Decision Trees

**Construction:** Recursively split data in each node to maximize purity until reaching maximum depth or min_samples_leaf / min_samples_split    
$I_{\text{new}} = \frac{N_l}{N} I(\text{left}) + \frac{N_r}{N} I(\text{right})$    
Goal: $\Delta I = I_{\text{old}} - I_{\text{new}} \to \text{max}$       
**Splitting criteria:**
- Classification:     
Gini = $\sum_{i = 1}^{n}p_i(1 - p_i)$ - the sum of probabilities of incorrectly classifying a random sample   
Entropy = $-\sum_{i = 1}^{n} p_i\log{(p_i)}$ - minimizing the "surprise" factor   
- Regression: Variance of the data - how "spread-out" the data is
Variance = $Var(y) = \frac{1}{N}\sum_{i \in R} (y_i - \={y_R})^2$   
Where $y_R = \frac{1}{N} \sum_{i \in R} y_i$       


## 14. Class Probabilities from Tree

Probability = (class count in leaf) / (total samples in leaf)

## 15. Tree Optimality

No guarantee of optimality - we use greedy algorithm which makes the split based on the maximum immediate gain at the moment    
So we are not aiming for global optimality    

## 16. Bias-Variance Decomposition

$Error = \mathbb{E}_{X,Y,\epsilon}\left[(a(x) - y(x))^2\right] = \mathbb{E}_{X,Y}\left[(a(x) - \mathbb{E}_{X,Y}[a(x)])^2\right]  + \left(\mathbb{E}_{X,Y}\left[a(x)\right] - f(x)\right)^2 +  \sigma^2 = \text{Variance} + \text{Bias}^2  + \text{Noise}$

- **Bias:** How the prediction differs from the actual function $f(x)$    
- **Variance:** Variance of the data - how spread-out it is
- **Irreducible error:** Data noise   

## 17. Bagging

**Definition:**     
1. Make $B$ bootstrap samples from the original data (each containing $n$ samples)    
2. Create $B$ deep desicion trees trained on these bootstraps: $f_1, f_2, f_3, ... , f_n$   
3. Get a final prediction as the average prediction over all trees: $\^{y} = \frac{1}{B}\sum_{i = 1}^{B}f_i(x)$    
**Effect:** Reduces variance, minimal effect on bias.

## 18. Random Forest

Bagging + at each node we choose $m < p$ features (randomly) to consider for the best split     
Differences: More decorrelated trees than vanilla bagging.    

## 19. Gradient Boosting    

Idea: we want to have a final prediction as the sum of predictions.   
$a_N(x) = b_{0}(x) + \sum_{i = 1}^{N}b_i(x)$   

Step 1. We first train an algorithm on $Y$ to obtain $b_{0}(x)$   
That is, $b_{0}(x) = \arg \min _{b}{(\sum_{i = 1}^{n}\frac{1}{2}(b(x_i) - y_i)^2)}$   

Step 2. Calculate $b_{K}(x)$      
We know that $L(y, a_K(X)) = L(Y, a_{K - 1}(X) + b_{K}(X))$ and our goal is to find such $b_{K}(X)$ that minimizes this loss function    
To do that, let's find such $s_{K}$ that minimizes $L(Y, a_{K - 1}(X) + s_{K})$   
We know that $s_{K} = -\nabla_{T} L(Y, T)$ at the point $T = a_{K - 1}(X)$   

Note: $a(X)$ is a vector we obtain by calculating $a(x_i)$ for all $x_i \in X$    
$a(X) = (a(x_1), ..., a(x_n))^T$ 

Step 3. Once we know $s_{K}$, we just train our algorithm on it to obtain $b_{K}(x)$:     
$b_{K}(x) = \arg \min _{b}{(\sum_{i = 1}^{n}\frac{1}{2}(b(x_i) - S_{K}(i)))}$    

Step 4. Repeat until we find all $a_N(x)$ - that is our model   

For MSE Loss function:    

If $L(Y, T) = \frac{1}{2}\|Y - T\|_2^2$ - Sum of Squares    
Then $-\nabla_{T} L(Y, T) = Y - T$   
At a point $T = a_{K - 1}(X)$ we calculate $s_{K}(X) = -\nabla_{T} L(Y, T) = Y - T = Y - a_{K - 1}(X)$    
So each $b_{K}(x)$ is trained on $\left(Y - a_{K - 1}(X)\right) = \left(Y - \sum_{i = 1}^{K - 1}b_i(X)\right)$   

## 20. Tree Depth

**Gradient Boosing:** depth <= 6 (they are weak learners) and we want to prevent overfitting. Deep trees would quickly overfit and all subsequent trees will overfit even more     
**Random Forest:** Deeper trees (fully grown, 10 and more)       
Trees are independent, each has a high variance (a bit overfitted) and low bias. When averaging over all trees, we reduce Variance. If we used low trees with a high bias, our final model would also have a high bias, which is not perfect    

## 21. Anomaly Types    

1. Global (Point) anomalies (points that deviate significantly from the rest of the dataset)    
2. Contextual (conditional) anomalies (temperature goes below zero during the summer)
3. Collective anomalies (network intrusion pattern)   

## 22. Anomaly Detection Methods

1. **Isolation Forest:**    
Select point to isolate, the start randomly selecting a feature and a value by which to separate. If the point is higher then the value, update the lower boundary for this feature. If the point is lower then the value, update the upper doundary for this feautre. Repeat until the point is isolated. The less steps you did, the easier it is to isolate the point, which means the point is more likely to be an outlier.    
2. **One-class SVM:**   
Idea: transform the feature space and draw the separating hyperplane so that the observations lie as far away from the origin as possible. As a result, we get a boundary on one side of which lie the most "dense" and similar observations from our training sample, and on the other side there will be anomalous values that are not similar to all the others

3. **Sigma** Just consider outliers those points which lie outside of 3 sigma interval where sigma is the Variance of the sampling    

4. **CUMSUM**   

$$ \begin{array}{l l}
\left\{ \begin{array}{l l}
s[t] = x[t] - x[t-1] \\
g^+[t] = max\left(g^+[t-1] + s[t]-drift,\; 0\right) \\
g^-[t] = max\left(g^-[t-1] - s[t]-drift,\; 0\right)
\end{array} \right. \\
\\
\; if \;\;\; g^+[t] > threshold \;\;\; or \;\;\;  g^-[t] > threshold: \\
\\
\left\{ \begin{array}{l l}
t_{talarm}=t \\
g^+[t] = 0 \\
g^-[t] = 0
\end{array} \right.
\end{array} $$

## 23. K-means

**Use:** Clustering  
**Procedure:**
1. Initialize K centroids
2. Assign points to nearest centroid
3. Update centroids as cluster means
4. Repeat 2-3 until convergence $\sum_{i = 1}^{K}W(C_{i}) \to \min_{C_i}$            

## 24. Low-rank Matrix Factorization

**Definition:** Approximate matrix as product of lower-rank matrices  
**Compression:** Captures essential patterns with fewer parameters

## 25. SVD & PCA

**SVD:** Matrix decomposition $A = U\Sigma V^T$     
Where $U$ - Unitary matrix    
$\Sigma$ - diagonal matrix containing singluar values   
$V^T$ - unitary matrix    
Reduced SVD: $M_{m\times n}=U_{m\times r}\Sigma _{r\times r}V_{r\times n}^{\top }$    
**PCA:** Uses SVD to find orthogonal directions of maximum variance  
1. Center the data (make the mean zero): $\={X} = X - \text{mean}$    
2. Compute the covariance matrix $\Sigma = \frac{1}{n - 1} \={X}^T\={X}$    
3. Find eigenvectors (principal directions) and eigenvalues (explained variances in those directions): $\mathbb{\Sigma} \mathbb{v}_i = \lambda_{i}\mathbb{v}_i$     
4. Why the eigenvectors and eigenvalues represents variances?     
Let's project data on a unit vector $w$: $z = \={X}w$   
Variance of the projection is: $Var(z) = \frac{1}{n - 1}z^Tz = w^T\Sigma w$    
We want to maximize $w^T \Sigma w$ subject to $w^Tw = 1$    
To maximise, we use Lagrange multipliers $L(w, \lambda) = w^T \Sigma w - \lambda (w^Tw - 1)$    
Taking the derivative and setting it to zero: $\frac{dL}{dw} = 2 \Sigma w - 2 \lambda w$    
We get: $\Sigma w = \lambda w$    
This is the exact equation for finding eigenvectors and eigenvalues!    
Meaning: eigenvectors of $\Sigma$ give directions of maximum variance   
Eigenvalues are the amounts of variance in those directions, because    
$Var(z) = w^T \Sigma w = w^T \lambda w = \lambda w^T w = \lambda$       
**Applications:** Dimensionality reduction, data compression, noise reduction

## 26. A/B Testing for Models

Split traffic randomly between models, compare metric (accuracy, revenue), use statistical tests to determine significance.   

## 27. Neural Networks

**Perceptron:** $f(x) = \phi{(w^Tx + b)}$ - artificial neuron that takes multiple inputs and applies a function to it, passing the result to next neurons   
**Fully-Connected Artifitial Neural Network:** Each neuron is connected to every neuron in the next layer   
For a layer $l$:    
$\mathbf{z}^{(l)}=\mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)}$    
$\mathbf{a}^{(l)}=g(\mathbf{z}^{(l)})$    
Where:    
$\mathbf{a}^{(l-1)}$ is the activation vector (outputs) from the previous layer $l-1$. This is the input to the current layer.    
$\mathbf{W}^{(l)}$ is the weight matrix for layer $l$. Each row corresponds to a neuron in the current layer, and each column corresponds to a neuron in the previous layer.    
$\mathbf{b}^{(l)}$ is the bias vector for layer $l$.    
$\mathbf{z}^{(l)}$ is the pre-activation or net input vector (the linear output) for layer $l$.   
$g$ is the activation function (non-linearity) applied element-wise to the vector $\mathbf{z}^{(l)}$.   
$\mathbf{a}^{(l)}$ is the final activation vector (output) of layer $l$.    
**Non-linearities:** ReLU, sigmoid, tanh

## 28. SGD for ANN Training

**Process:**
1. Forward pass: compute predictions
2. Backward pass: compute gradients via chain rule
3. Update weights: $w^{(t)} = w^{(t-1)} - \eta_t \nabla Q(w^{(t-1)})$    

**Computation graph:** Represents mathematical operations as a directed acyclic graph where nodes represent operations or values, edges repserent a flow of data from one operation to the next   

It enables the differentiation in a chain rule to be done automatically   

## 29. NLP Tasks & Deep Learning

**Sentiment Analysis:**  
   *Task:* Classify text sentiment  
   *DL solution:* LSTM (Long Short-Term Memory Network) processes sequence and combines the information from the current word and words processed so far, which allows the model to build a contextual understanding    

**Machine Translation:**  
   *Task:* Translate between languages  
   *DL solution:* Encoder-decoder architecture with Attention (transformers)    

1. We have an input sentence and a target sentence (translated text we are getting)
2. Calcalate a masked attention for a target sentence we have so far (each token in a target stores information about all previous tokens that come before it in a target)    
3. Then calculate an attention matrix for tokens in a target that additionally stores information about the input text 
4. It goes through a Feed-Forward Neural Network to make the vector non-linear    
5. We take the last row of the matrix   
6. Project it onto a Vocabulary matrix and choose the word with the highest probability   


------

## Quiz Questions #1:

In linear regression, why is the cost function usually chosen as Mean Squared Error (MSE)?

- It’s convex, differentiable, and easy to optimize with gradient descent.

Which of the following best indicates overfitting?

- High training R² but low test R²

$R^2 = \frac{\text{ESS}}{\text{TSS}} = \frac{\sum_{i = 1}^{n}(\^{y_i} - \={y_i})^2}{\sum_{i = 1}^{n}(y_i - \={y_i})^2}$   

$\text{Adjusted } R^2 = 1 - (1 - R^2) \frac{n - 1}{n - p - 1}$   

If the learning rate $\eta$ is too high, what typically happens?    

- Diverges or oscillates around the minimum.    

(If $\eta$ is too low, it converges slowly)   



## Quiz Questions #2: 

#### Which of the following are true about the logistic (logit) regression model?

- It models the log-odds of the positive class as a linear combination of input features.
- It can be trained using maximum likelihood estimation, often optimized via gradient-based methods.    

#### In the context of Support Vector Machines (SVMs), which statements are correct?

- The kernel trick allows SVMs to operate in high-dimensional feature spaces without explicitly computing coordinates.
- For linearly separable data, the hard-margin SVM finds the maximum-margin hyperplane.   

#### Which properties hold true for the ROC-AUC metric in binary classification?

- It is insensitive to class imbalance.
- It measures the trade-off between true positive rate and false positive rate.

#### Which metrics are commonly used to evaluate binary classification models?

- Accuracy
- ROC-AUC
- F1-score

#### Which of the following statements are true about the ElasticNet regularization method in logistic regression?

- It combines both L1 (Lasso) and L2 (Ridge) penalties.
- It can perform feature selection and handle multicollinearity simultaneously.

#### Which of the following statements are true for a classification task?

- Classification is a type of supervised learning
- Classification predicts a categorical (discrete) target variable
- Classification can be binary or multiclass

#### Which statements accurately describe Stochastic Gradient Descent (SGD) in the context of training linear models like logistic regression?

- It can converge faster than batch gradient descent for large datasets, though with more noise in updates.
- Learning rate scheduling often improves convergence stability.

#### Which of the following are true regarding model evaluation using the ROC-AUC in practical classification settings?

- ROC-AUC is threshold-invariant—it evaluates performance across all possible classification thresholds.
- It remains meaningful even when class distribution in the test set differs from the training set. 

#### Which of the following are advantages or characteristics of using the Bag of Words (BoW) model in text classification?

- It enables the use of standard ML classifiers on textual data via numerical features.
- It can be extended to include n-grams to partially capture local context.

## Quiz Questions 3

#### In a regression tree, the squared error impurity at a node $t$ is defined as $i(t) = \frac{1}{\eta_t} \sum_{i \in t} (y_i - \={y_t})$, where $\={y_t}$ is the mean response in node $t$. When splitting node $t$ into left ($t_L$) and right ($t_R$) children, the impurity decrease is: $\Delta i = i(t) - (\frac{\eta_{t_L}}{\eta_t} \cdot i(t_L) + \frac{\eta_{t_R}}{\eta_t} \cdot i(t_R))$
 

Which of the following are true about this criterion in the context of Random Forests?

- $\Delta i \ge 0$ always, since the best split minimizes weighted impurity  

- This impurity decrease is used to compute MDI feature importance  

#### In a Random Forest classifier with $B$ trees, the generalization error bound can be expressed in terms of strength $s$ and correlation $\={p}$ as: $\text{Generalization Error} \le \={p} \cdot \frac{1 - s^2}{s^2}$

Assuming this simplified form, which of the following improve (i.e., decrease) this upper bound?

- Increasing the strength $s$ of the ensemble (e.g., higher margin)

- Using feature subsampling (e.g., $m < p$ features per split)  

#### Which statements about OOB error for a Random Forest are correct?

- OOB error provides an unbiased estimate of test error without requiring a separate validation set.

- As $B \to \infty$, the OOB estimate converges to leave-one-out cross-validation error (that is because approximately $\frac{1}{e}$ of all trees do not contain a particular OOB sample, so as $B \to \infty$, there are more and more trees that didn't train on our OOB sample, and it is similar to Leave One Out which is cross-validated on all of the trees)

#### In the context of Random Forests, the expected generalization error is bounded by the strength $s$ and the correlation $\={p}$ between trees, as given by: $\text{Generalization Error} \le \={P_{err}} - \frac{s^2}{p^2}$
 
Which of the following statements correctly describe the implications of this inequality?

- Stronger individual trees (higher $s$) improve generalization, provided correlation is controlled

- Decreasing correlation among trees (e.g., via feature bagging) tightens the error bound

#### In a Random Forest, the Gini importance (Mean Decrease in Impurity) for feature $X_j$ is computed as: $\text{Importance}(X_j) = \sum_{t \in \square} \Delta Gini(t, X_j) \cdot \eta_t / N$ where $\square$ is the set of all trees, $\eta_t$ is the number of samples at node $t$, $N$ is total samples, and $\Delta Gini(t, X_j)$ is the impurity reduction from splitting on $X_j$ at node $t$. 

Which statements are valid?

- It is computed only on in-bag samples during training, not on OOB or test data

- This measure is biased toward continuous or high-cardinality features even if they are uninformative

#### In a regression Random Forest with $B$ trees, the prediction for input $x$ is given by $\^{f}(x) = \frac{1}{B}\sum_{b = 1}^{B} \^{f_i}(x)$. 

Which of the following statements about the variance of this ensemble predictor are true, assuming tree predictions are identically distributed with variance $\sigma^2$ and pairwise correlation $\rho$?

- $Var(\^{f}(x)) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$ (that is because $Var(\^{f}(x)) = \frac{1}{B^2} (B Var(\^{f_i}) + \sum_{i \ne j} Cov(\^{f_i}, \^{f_j}))$ and $Cov(\^{f_i}, \^{f_j}) = \sigma^2 \rho$)

- As $B \to \infty$, $Var(\^{f}(x)) \to \rho \sigma^2$

In ensemble learning, the bias-variance decomposition of the expected squared error for an ensemble of $B$ regressors $h_b(x)$ gives: $\mathbb{E}[(y - \={h}(x))^2] = Bias^2 + \frac{1}{B} Var(h(x)) + \big(1 - \frac{1}{B}\big) Cov(h_i(x), h_j(x))$ where $\={h}(x) = \frac{1}{B} \sum_{i = 1}^{B} h_i(x)$. 

Which statements are correct regarding Random Forests?

- Random Forests primarily reduce variance (not bias) compared to a single deep tree

- Feature randomness (mtry < p) reduces covariance between trees, lowering ensemble error

#### In a Random Forest with $B$ trees, the out-of-bag (OOB) error estimate for a sample $x_i$ is computed using only trees that did not include $x_i$ in their bootstrap sample. Given that each bootstrap sample includes approximately 63.2% of the data on average, what is the expected number of trees that contribute to the OOB prediction for $x_i$?

- $0.368 \cdot B$

#### The probability that a specific training instance $x_i$ is not selected in a single bootstrap sample of size $N$ (drawn with replacement from $N$ instances) is approximately: $P_{OOB} = \big( 1 - \frac{1}{N}\big)^N \approx \frac{1}{e}$
 

Which of the following follow from this result in Random Forests?

- Approximately 63.2% of samples are used in each tree’s training set
- Each tree’s OOB set provides a natural validation subset

#### Consider the feature importance measure in Random Forest based on Mean Decrease in Impurity (MDI). For a feature $j$, its importance is often computed as: $MDI_j = \frac{1}{B} \sum_{i = 1}^{B} \sum_{t \in \square_{b} : \text{split on } j} \frac{\eta_t}{N} \Delta I (s_t, t) $ where $\eta_t$ is the number of samples reaching node $t$, $N$ total samples, and $\Delta I (s_t, t)$ is the impurity decrease from the split. 

Which statements about MDI are correct?

- MDI tends to favor features with more categories or higher cardinality (meaning it has many unique values relative to the total number of samples). In those cases there will possibly be many splits on this feature 
- MDI can be biased even when a feature is independent of the target 

## Quiz Questions 4

#### In the context of AdaBoost, the weight update rule for misclassified samples at iteration $t$ is given by: $w_i^{(t + 1)} = w_i^{(t)} \cdot e^{\alpha_{t}}$ Which of the following statements about this update are correct?

$\alpha_t > 0$ for trees (learners) in the ensemble that were mostly correct  

Meaning if the tree is good, it gets huge increase in weight for the few misclassifiers it made

- The exponential form ensures misclassified samples receive higher weights for the next iteration.
- This update enforces adaptivity by focusing subsequent weak learners on harder (previously misclassified) instances.

#### In AdaBoost, the weight update rule for misclassified samples is given by: $w_i^{(t + 1)} = w_i^{(t)} \cdot exp(\alpha_{t} \cdot I(y_i \ne y_i^{(t)}))$

- $\alpha_t$ is larger when the weak learner at iteration 𝑡 has lower error, encouraging greater emphasis on hard-to-classify samples

- The indicator function $I(y_i \ne y_i^{(t)})$ ensures only misclassified samples receive increased weights.

- Weights are normalized after each update so they form a probability distribution.

#### The silhouette coefficient $s(i)$ for a data point $i$ in clustering is defined as: $s(i) = \frac{b(i) - a(i)}{max(a(i), b(i))}$ where $a(i)$ is the average intra-cluster distance and $b(i)$ is the lowest average inter-cluster distance. 

Which are true?

- $s(i)$ ranges from -1 to 1; higher values indicate better clustering
- If $s(i) < 0$, point $i$ may be assigned to the wrong cluster.

#### In Boosting, the final prediction $H(x)$ of a model combining $T$ weak learners is: $H(x) = sign \big( \sum_{t = 1}^{T} \alpha_{t} h_t(x)\big)$

- Each weak learner $h_t(x)$ contributes proportionally to its accuracy via weight $\alpha_{t}$
- The sign function ensures binary classification output (e.g., -1 or +1).

#### In DBSCAN clustering, a point $p$ is considered a core point if: $| \{q \in D : dist(p, q) \le \epsilon\}| >= MinPts$

- A core point has at least MinPts points (including itself) within its $\epsilon$-neighborhood

- DBSCAN can find arbitrarily shaped clusters because it relies on density connectivity, not distance to centroids.

#### In Isolation Forest, the anomaly score for a sample $x$ is: $s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$ where $E(h(x))$ is the average path length and $c(n)$ is the average path length of unsuccessful search in BST. 

Which interpretations are correct?

- $c(n)$ normalizes path length by expected value under random partitioning (no anomalies).
- The exponential decay form ensures scores are bounded in $(0, 1]$, with higher = more anomalous.










