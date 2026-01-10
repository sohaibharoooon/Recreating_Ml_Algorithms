import numpy as np

class MeraRidge:
    """
    Recreating Sklearn class Ridge
    from scratch  Using OLS(ordinary least square)
    technique

    Parameter
    --------
    alpha : default = 0.1 
    Constant that multiplies the L2 term, controlling regularization strength.
    alpha must be a non-negative float
    """

    def __init__(self, alpha = 0.1):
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
        X_train = np.insert(X_train, 0, 1, axis=1)
        I = np.identity(X_train.shape[1])
        I[0][0] = 0
        result = np.linalg.inv(np.dot(X_train.T,X_train) + self.alpha * I).dot(X_train.T).dot(y_train)
        self.intercept_ = result[0]
        self.coef_ = result[1:]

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
    
