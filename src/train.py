import json,joblib
from .config import MODEL_DIR,REPORT_DIR
from .data import load_data
from .pipeline import build_models,fit_model,measure_inference,metrics

def train_all():
    MODEL_DIR.mkdir(parents=True,exist_ok=True); REPORT_DIR.mkdir(parents=True,exist_ok=True)
    Xtr,Xte,ytr,yte,*_=load_data(); results={}
    names={"Linear SVM":"linear_svm","RBF SVM":"rbf_svm","Neural Network (MLP)":"neural_network_mlp"}
    for name,est in build_models().items():
        print("Training",name); model=fit_model(est,Xtr,ytr); pred=model.predict(Xte)
        m=metrics(yte,pred); m["inference_ms_per_window"]=measure_inference(model,Xte); results[name]=m
        joblib.dump(model,MODEL_DIR/(names[name]+".joblib")); print(m)
    (REPORT_DIR/"model_metrics.json").write_text(json.dumps(results,indent=2))
    return results
if __name__=="__main__": train_all()
