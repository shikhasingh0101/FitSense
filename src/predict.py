import joblib,numpy as np,pandas as pd
from .config import MODEL_DIR

def predict_window(values,model="rbf_svm",feature_names=None):
    """Predict one engineered 561-feature vector, not raw sensor samples."""
    a=np.asarray(values,dtype=float).reshape(1,-1)
    if a.shape[1]!=561: raise ValueError(f"Expected 561 features, got {a.shape[1]}")
    path=MODEL_DIR/(model+".joblib")
    if not path.exists(): raise FileNotFoundError("Train models before prediction.")
    names=feature_names or [f"f{i}" for i in range(561)]
    return joblib.load(path).predict(pd.DataFrame(a,columns=names))[0]
