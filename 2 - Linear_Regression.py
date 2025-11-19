import numpy as np

class LinearRegression:
    def __init__(self, lr = 0.001, n_iters = 1000): # Defining the parameters like learning rate, no of iterations, weights, bias:
       self.lr = lr
       self.n_iters = n_iters
       self.weights = None
       self.bias = None

    def fit(self, X, y): #Takes training samples and its corresponding labels as input:
        # init parameters:
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.weights) + self.bias # y = wx + b

            dw = (1/n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1/n_samples) * np.sum(y_predicted - y) 

            # Gradient Descent:
            self.weights -=self.lr*dw
            self.bias -=self.lr*db


    def predict(self, X): #Returns the predicted labels
         y_predicted = np.dot(X, self.weights) + self.bias # y = wx + b

         return y_predicted
       

if __name__ == '__main__':
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn import datasets
    import matplotlib.pyplot as plt

    X, y = datasets.make_regression(n_samples=100, n_features=1,noise=20,random_state=4)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)     # X_train.shape = (80,1), y_train.shape = (80,)
    
    """
    # Visualizing Data:
    fig = plt.figure(figsize=(8,6))
    plt.scatter(X[:, 0], y, color = "b", marker="o", s = 30)
    plt.show()
    """
    
    regressor = LinearRegression(lr=0.01)
    regressor.fit(X_train, y_train)
    predicted = regressor.predict(X_test)

    def mse(y_true, y_predicted):
        return np.mean((y_true - y_predicted)**2)
    
    mse_value = mse(y_test, predicted)
    print(mse_value) 
    
    # Visualizing the regression line:
    cmap = plt.get_cmap('viridis')
    fig = plt.figure(figsize=(8,6))
    m1 = plt.scatter(X_train, y_train, color = cmap(0.9), s = 10)
    m1 = plt.scatter(X_test, y_test, color = cmap(0.5), s = 10)
    plt.plot(X_test,predicted, color = 'black', linewidth = 2, label = "prediction")
    
    # y_pred_line = regressor.predict(X) 
    #plt.plot(X,y_pred_line, color = 'black', linewidth = 2, label = "prediction") #to visualize whole dataset
    
    plt.show()


