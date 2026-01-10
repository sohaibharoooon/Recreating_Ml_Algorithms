import numpy as np

class MeraRidgeGD:
    """
    Recreating Sklearn class Ridge
    from scratch  Using Gradient Descent
    technique

    Parameter
    --------
    alpha : default = 0.1 
    Constant that multiplies the L2 term, controlling regularization strength.
    alpha must be a non-negative float
    epochs : 
    """

    def __init__(self,learning_rate: float, epochs: int, alpha: float = 0.1):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None
    
    def fit(self,X_train, y_train):
        """
        Traing model on Data

        Parameters
        -------

        X_train : Features of training data
        y_train : Label of training data
        """
        self.coef_ = np.ones(X_train.shape[1])
        self.intercept_ = 0
        theta = np.insert(self.coef_, 0, self.intercept_)

        X_train = np.insert(X_train, 0, 1, axis=1)
        for _ in range(self.epochs):
            theta_der = np.dot(X_train.T,X_train).dot(theta) - np.dot(X_train.T,y_train) + self.alpha*theta
            theta = theta - self.learning_rate*theta_der
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]

    def predict(self, X_test) -> np.ndarray:
        """
        Predict using Model

        Parameters
        ----------
        X_text : Feature of testing data

        Return
        -------
        Returns Predicted values
         """
        return np.dot(X_test, self.coef_) + self.intercept_
    
