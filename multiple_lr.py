import numpy as np

class MultipleLinearRegression:
    def __init__(self,l1=0,l2=0,lr=0.01,it=5000):
        self.l1=l1; self.l2=l2; self.lr=lr; self.it=it

    def fit_gd(self,X,y):
        X=np.c_[np.ones(len(X)),X]
        self.b=np.zeros(X.shape[1])
        for _ in range(self.it):
            e=X@self.b-y
            g=2*X.T@e/len(y)+2*self.l2*self.b+self.l1*np.sign(self.b)
            self.b-=self.lr*g

    def predict(self,X):
        X=np.c_[np.ones(len(X)),X]
        return X@self.b
