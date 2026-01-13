class MeraSimpleLR:
  """
  creating a simple linear regression 
  which work only one input colum
  """

  def __init__(self):
    self.m = None
    self.b = None

  def fit(self, X_train, y_train):

    num = 0
    den = 0

    for i in range(X_train.shape[0]):

     num += ((X_train[i] - X_train.mean())*(y_train[i] - y_train.mean()))
     den += ((X_train[i] - X_train.mean())*(X_train[i] - X_train.mean()))

    self.m = num/den
    self.b = y_train.mean() - (self.m * X_train.mean())

  def predict(self, X_test):
    l = []
    for i in X_test:
        l.append((self.m * i) + self.b)
    return l