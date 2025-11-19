import numpy as np
from collections import Counter

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum(x1 - x2)**2)

class KNN:
    def __init__(self,k=3): #No of classes
        self.k = k
    
    def fit(self, X, y): # X: Training samples, y = Training labels
        self.X_train = X
        self.y_train = y

    def predict(self, X): # Predict new samples
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)
    
    def _predict(self, x):
        # Compute distances:
        distances = [euclidean_distance(x, x_train) for x_train in self.X_train]

        # Get the k nearest samples, labels:
        k_indices = np.argsort(distances)[: self.k] #Sort the dist and return the indices
        k_nearest_labels = [self.y_train[i] for i in k_indices] # Gives labels of our nearest neighbours

        # Majority votes, Most common Class labels:
        most_common = Counter(k_nearest_labels).most_common(1) # gives the tuple [(a,b)] where a is the most common item appearing b times
        
        return most_common[0][0]
    
if __name__ == '__main__':
        
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

    iris = datasets.load_iris()

    X, y = iris.data, iris.target

    #Training samples, test samples and associated Training labels and test labels:
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=1234)

    classifier = KNN(k=10)
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    acc = np.sum(predictions == y_test) / len(y_test) # Each pred that is correct as correct label adds / y_test
    print(acc)