class Model:
    def __init__(self,p): self.p=float(p)
    def predict(self,X):
        import numpy as np
        return np.full(len(X),self.p,dtype=np.float64)
def fit(X,y,observed,propensity,feature_names,seed=1729):
    import numpy as np
    take=np.asarray(observed,dtype=bool);w=1/np.asarray(propensity)[take]
    return Model(np.average(np.asarray(y)[take],weights=w))
