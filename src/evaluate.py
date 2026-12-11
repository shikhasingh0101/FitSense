import json,matplotlib.pyplot as plt,seaborn as sns
from sklearn.metrics import confusion_matrix,classification_report
from .data import load_data
from .pipeline import build_models,fit_model
from .config import REPORT_DIR,FIGURE_DIR

def run_error_analysis(model_name="RBF SVM"):
    Xtr,Xte,ytr,yte,*_=load_data(); pipe=fit_model(build_models()[model_name],Xtr,ytr); pred=pipe.predict(Xte)
    labels=sorted(yte.unique()); cm=confusion_matrix(yte,pred,labels=labels)
    REPORT_DIR.mkdir(parents=True,exist_ok=True); FIGURE_DIR.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,7)); sns.heatmap(cm,annot=True,fmt="d",xticklabels=labels,yticklabels=labels,cmap="Blues",ax=ax)
    ax.set(xlabel="Predicted",ylabel="Actual",title=model_name+" confusion matrix"); fig.tight_layout(); fig.savefig(FIGURE_DIR/"confusion_matrix.png")
    report=classification_report(yte,pred,output_dict=True,zero_division=0)
    (REPORT_DIR/"classification_report.json").write_text(json.dumps(report,indent=2))
    return {"labels":labels,"matrix":cm.tolist(),"sitting_as_standing":int(((yte=="SITTING")&(pred=="STANDING")).sum()),"standing_as_sitting":int(((yte=="STANDING")&(pred=="SITTING")).sum()),"report":report}
if __name__=="__main__": print(run_error_analysis())
