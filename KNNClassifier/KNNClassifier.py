import numpy as np
from collections import Counter

class MeraKNNClassifier:
    """
    Replicating sklearn KNeighborsClassifier
    class
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self,X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test:np.array):
        pred = []
        for i in range(len(X_test)):
            norm = np.linalg.norm(self.X_train - X_test[i], axis=1)
            neighbors = sorted(list(enumerate(norm)),key=lambda x:x[1])[0:self.n_neighbors]   
            label = self.__majority_count(neighbors)
            pred.append(label)            
        return np.array(pred)
    
    def __majority_count(self,neighbors):
        votes = []
        for i in neighbors:
            votes.append(self.y_train[i[0]])
        votes = Counter(votes)
        label = votes.most_common(1)[0][0]
        return label