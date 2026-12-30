import numpy as np

def lap(x):
    return (np.roll(x,1,-1)+np.roll(x,-1,-1)+np.roll(x,1,-2)+np.roll(x,-1,-2)-4*x)/16.

def rhs(x,p):
    u,v=x[:,0],x[:,1]
    f,k=p[:,0,None,None],p[:,1,None,None]
    r=u*v*v
    return np.stack((.16*lap(u)-r+f*(1-u),.08*lap(v)+r-(f+k)*v),axis=1)

def fit(states,params,seed):
    return None

def predict(model,history,params):
    x=history[:,-1].astype(np.float64).copy()
    p=params.astype(np.float64)
    out=np.empty((len(x),32,2,32,32),dtype=np.float64)
    for t in range(32):
        for sub in range(8):
            a=rhs(x,p)
            x=x+.5*(a+rhs(x+a,p))
        out[:,t]=x
    return out
