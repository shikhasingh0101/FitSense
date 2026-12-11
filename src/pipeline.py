import time, numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC,SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,f1_score

def build_models(seed=42):
    return {"Linear SVM":LinearSVC(C=.5,dual="auto",random_state=seed,max_iter=10000),
            "RBF SVM":SVC(C=10,gamma="scale",kernel="rbf"),
            "Neural Network (MLP)":MLPClassifier(hidden_layer_sizes=(128,64),activation="relu",solver="adam",alpha=1e-4,batch_size=128,max_iter=100,early_stopping=True,random_state=seed)}
def fit_model(model,X,y):
    pipe=Pipeline([("scaler",StandardScaler()),("classifier",model)])
    return pipe.fit(X,y)
def measure_inference(pipe,X,repeats=5):
    sample=X.iloc[:min(256,len(X))]; pipe.predict(sample); times=[]
    for _ in range(repeats):
        t=time.perf_counter(); pipe.predict(sample); times.append(time.perf_counter()-t)
    return float(np.median(times)/len(sample)*1000)
def metrics(y,p):
    return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,average="macro"))}
