from pathlib import Path
import numpy as np,pandas as pd,os,json,hashlib
from sklearn.metrics import *
from pathlib import Path
root = Path(__file__).resolve().parents[1]
out = root / 'outputs' / 'sensitivity'
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
orig = root / 'outputs' / 'baseline'
ref=pd.read_excel(orig/'Table_Model_Performance_7Models.xlsx').set_index('Model')
cv=pd.read_excel(orig/'Table_CrossValidation_7Models.xlsx').set_index('Model')
saved=pd.read_excel(orig/'Table_Test_Predictions_7Models.xlsx')
hold=pd.read_csv('holdout.csv',float_precision='round_trip')
folds=pd.read_csv('cv_predictions.csv',float_precision='round_trip')
assert len(hold)==48 and len(folds)==950 and folds.groupby('Repeat').RowIndex.nunique().eq(190).all()
assert not set(folds.RowIndex)&set(hold.RowIndex)
keys=[k for k in hold.columns[4:] if not k.endswith('_class')]
assert len(keys)==23
def metrics(g,key):
    y=g.Truth;z=g[key];l=g[key+'_class'] if key!='Score' else z>=1
    tn,fp,fn,tp=confusion_matrix(y,l).ravel()
    return dict(AUC=roc_auc_score(y,z),Accuracy=(tp+tn)/len(y),BalancedAcc=(tp/(tp+fn)+tn/(tn+fp))/2,
      Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),PPV=tp/(tp+fp) if tp+fp else np.nan,NPV=tn/(tn+fn) if tn+fn else np.nan,
      F1=2*tp/(2*tp+fn+fp),MCC=matthews_corrcoef(y,l),AP=average_precision_score(y,z),
      Brier=brier_score_loss(y,z) if key!='Score' else np.nan,TN=tn,FP=fp,FN=fn,TP=tp)
fm=pd.DataFrame([dict(Key=k,Repeat=r,Fold=f,**metrics(g,k)) for (r,f),g in folds.groupby(['Repeat','Fold']) for k in keys])
hm=pd.DataFrame([dict(Key=k,**metrics(hold,k)) for k in keys]).set_index('Key')
rm=fm.drop(columns='Fold').groupby(['Key','Repeat']).mean().reset_index()
avg=rm.groupby('Key').mean(numeric_only=True)
first=rm[rm.Repeat==1].set_index('Key')
# Same bootstrap patients across models, preserving positive and negative counts.
rng=np.random.default_rng(42)
pos=np.where(hold.Truth==1)[0];neg=np.where(hold.Truth==0)[0]
pairs=[(rng.choice(pos,len(pos)),rng.choice(neg,len(neg))) for i in range(2000)]
ip,ineg=map(np.array,zip(*pairs))
def boot(z):
    diff=z[ip][:,:,None]-z[ineg][:,None,:]
    return ((diff>0)+.5*(diff==0)).mean(axis=(1,2))
bs={k:boot(hold[k].values) for k in keys}
rows=[];verification=[]
for k in keys:
    variant,name=k.split('_') if k!='Score' else ('Score','Pain + swelling')
    base='Full_'+(name if name in ref.index and variant!='Symptoms' else 'RandomForest')
    diff=bs[k]-bs[base]
    lo,hi=np.quantile(bs[k],[.025,.975]);dl,du=np.quantile(diff,[.025,.975])
    h=hm.loc[k]
    repeats=rm[rm.Key==k].AUC
    rows.append(dict(Analysis=variant,Model=name,OriginalCV=cv.loc[name,'CV_AUC_mean'] if name in ref.index and variant!='Symptoms' else None,
      FirstCV=first.loc[k,'AUC'],RepeatedCV=avg.loc[k,'AUC'],FoldSD=fm[fm.Key==k].AUC.std(),RepeatSD=repeats.std(),MinRepeat=repeats.min(),MaxRepeat=repeats.max(),
      DeltaCV=avg.loc[k,'AUC']-avg.loc[base,'AUC'],OriginalTest=ref.loc[name,'AUC'] if name in ref.index and variant!='Symptoms' else None,
      TestAUC=h.AUC,Low=lo,High=hi,DeltaTest=h.AUC-hm.loc[base,'AUC'],DeltaLow=dl,DeltaHigh=du,Sensitivity=h.Sensitivity,Specificity=h.Specificity,Brier=h.Brier,Comparator=base))
    if variant=='Full':
        verification.append(dict(Model=name,OriginalCV=cv.loc[name,'CV_AUC_mean'],RunCV=first.loc[k,'AUC'],OriginalTest=ref.loc[name,'AUC'],RunTest=h.AUC,
          MaxProbabilityDifference=np.abs(saved[name+'_Probability']-hold[k]).max(),DifferentClasses=int((saved[name+'_Prediction']!=hold[k+'_class']).sum())))
summary=pd.DataFrame(rows)
verify=pd.DataFrame(verification)
print(verify.to_string(index=False))
print(summary[['Analysis','Model','RepeatedCV','DeltaCV','TestAUC','DeltaTest','DeltaLow','DeltaHigh','Sensitivity','Specificity','Brier']].round(4).to_string(index=False))
print('wins',rm.loc[rm[rm.Key.str.startswith('Full_')].groupby('Repeat').AUC.idxmax(),['Key','AUC']])
files=json.loads(Path('source_hashes.json').read_text())
assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==h for f,h in files.items())
print('unchanged',len(files))
tables={'Comparison':summary,'Replication':verify,'Holdout metrics':hm.reset_index(),'CV means':avg.drop(columns='Repeat').reset_index(),'Repeat metrics':rm,'Fold metrics':fm}
for key,frame in tables.items():frame.to_csv(key.replace(' ','_')+'.csv',index=False)
notes=[
('Scope','All seven original algorithms were refitted under each of three conditions. Full retains all 79 predictors with SMOTE. NoSide removes Leg_Right and Leg_Left only. NoSMOTE uses all 79 predictors without resampling or class weights.'),
('Symptoms','Score is the unweighted sum of binary Leg_Pain and Leg_Swelling (0–2). Its AUC uses all three levels. A score of at least one defines a positive result for threshold metrics. Brier is undefined for the raw score. Symptoms is a logistic regression fitted to the same two binary variables without resampling.'),
('Validation','The 190 development records were stratified into five folds five times using shuffle seeds 42–46. Repeat 1 recreates the original folds. All models use identical partitions. The original 48 hold-out records were excluded from every training fold.'),
('Training','Original hyperparameters and estimator seeds were retained. All preprocessing and resampling were fit within each training partition, then shared by models with the same inputs. Original model class predictions were used.'),
('Metrics','AUC means ROC AUC. AP is average precision. FirstCV uses the original five folds. RepeatedCV averages 25 fold AUCs. FoldSD describes 25 folds. RepeatSD, MinRepeat and MaxRepeat summarize five repeat means. These are descriptive, not confidence intervals.'),
('Comparisons','DeltaCV and DeltaTest are variant minus the concurrent full model for the same algorithm. Both symptom comparators use full Random Forest as reference. Higher AUC is better. Lower Brier is better. Counts in CV averages are mean counts per fold.'),
('Uncertainty','Low and High are 95% percentile limits for hold-out AUC. DeltaLow and DeltaHigh use paired differences from 2,000 stratified bootstrap draws with seed 42. These intervals condition on fitted models and do not capture training variability or multiple comparisons.'),
('Interpretation','Exploratory sensitivity analysis. The same 48 cases were previously examined. The symptom benchmark was motivated by observed feature rankings. No model selection or clinical threshold should be justified from these hold-out results alone.'),
('Data handling','The prediction CSV files include zero-based workbook row indices and outcomes. Keep these local during sharing. The workbook contains aggregate results only. Repeat 0 and fold 0 identify the hold-out.'),
('Reproduction','Run python code/baseline.py, python code/sensitivity.py and python code/summarize.py from the repository root. See requirements.txt and runtime.txt. See code/baseline.py for the original model definitions. No installation or retraining is required to open the report.'),
('Integrity',f'Verified {len(files)} source hashes. The 48 test indices and labels match the original export. Each repeat contains 190 distinct out-of-fold predictions per model. The Replication sheet compares the current baseline with the original exports.')]
tables={'Guide':pd.DataFrame(notes,columns=['Topic','Description']),**tables}
from openpyxl.styles import PatternFill,Alignment,Font
from openpyxl.utils import get_column_letter
from openpyxl import load_workbook
book='DVT_comparison.xlsx'
with pd.ExcelWriter(book,engine='openpyxl') as writer:
    for key,frame in tables.items():
        frame.to_excel(writer,sheet_name=key,index=False)
        w=writer.sheets[key]
        w.sheet_view.showGridLines=False
        w.freeze_panes='C2' if key=='Comparison' else 'B2'
        if key!='Guide':w.auto_filter.ref=w.dimensions
        for j,c in enumerate(frame.columns,1):
            width=max(14,len(c)+5)
            if frame[c].dtype=='object':width=max(width,min(35,frame[c].str.len().max()+4))
            if key=='Guide':width=[24,108][j-1]
            w.column_dimensions[get_column_letter(j)].width=width
        for i,row in enumerate(w.rows,1):
            w.row_dimensions[i].height=32 if i==1 else 86 if key=='Guide' else 22
            for j,cell in enumerate(row):
                color='14334C' if i==1 else 'D5F2EA' if key=='Comparison' and row[1].value=='RandomForest' else 'EFF5FA' if i%2==0 else 'FFFFFF'
                cell.fill=PatternFill('solid',fgColor=color)
                cell.font=Font(name='Calibri',size=11,bold=i==1 or j==0,color='FFFFFF' if i==1 else '15364E')
                cell.alignment=Alignment(vertical='center',wrap_text=True,horizontal='left' if cell.data_type=='s' else 'center')
                if isinstance(cell.value,float):cell.number_format='0.00E+00' if frame.columns[j]=='MaxProbabilityDifference' else '0.0000'
        w.sheet_properties.pageSetUpPr.fitToPage=True;w.page_setup.orientation='landscape';w.page_setup.fitToWidth=1;w.page_setup.fitToHeight=0;w.print_title_rows='1:1'
wb=load_workbook(book,read_only=True)
for k,frame in tables.items():assert wb[k].max_row==len(frame)+1
wb.close()
assert np.allclose(pd.read_excel(book,sheet_name='Comparison').RepeatedCV,summary.RepeatedCV)
from html import escape
html="""<!doctype html><html lang="en"><meta charset="utf-8"><title>DVT sensitivity analyses</title>
<style>body{font:16px/1.5 system-ui;color:#14334c;max-width:1120px;padding:3%;margin:auto}h1{font-size:36px;margin:8px 0}h2{border-top:2px solid #148477;padding-top:12px;margin:32px 0 12px}b,a{color:#08685e}table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:9px;text-align:right}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eff6f8}th{background:#153653;color:white}p{max-width:94ch}section{overflow:auto}@media print{@page{size:A4 landscape;margin:12mm}body{padding:0;font-size:10pt}table{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}section{overflow:visible}}</style>
<b>DVT RESEARCH &nbsp; / &nbsp; INTERNAL VALIDATION</b><h1>How stable are the original results?</h1>
<p>238 records · 190 development · 48 hold-out · 5 repeats × 5 folds</p><a href="DVT_comparison.xlsx">Open aggregate results workbook</a>"""
def display(frame):
    return '<section>'+frame.to_html(index=False,float_format=lambda x:f'{x:.4f}',na_rep='—',border=0,justify='right')+'</section>'
rf=summary[(summary.Model=='RandomForest')|summary.Analysis.isin(['Symptoms','Score'])].copy()
rf['Analysis']=['Two-symptom logistic' if s=='Symptoms' else 'Symptom sum' if s=='Score' else s for s in rf.Analysis]
html+='<h2>Random Forest and symptom benchmarks</h2>'+display(rf[['Analysis','FirstCV','RepeatedCV','TestAUC','DeltaTest','DeltaLow','DeltaHigh','Sensitivity','Specificity','Brier']])
html+='<p>DeltaTest compares each hold-out AUC with the original Random Forest specification. DeltaLow and DeltaHigh give paired 95% bootstrap limits. These analyses reuse the original test sample.</p>'
for field,title in [('RepeatedCV','Mean ROC AUC across 25 development folds'),('TestAUC','ROC AUC on the original hold-out')]:
    a=summary[summary.Analysis.isin(['Full','NoSide','NoSMOTE'])].pivot(index='Model',columns='Analysis',values=field).sort_values('Full',ascending=False)
    a.insert(0,'Original CV' if field=='RepeatedCV' else 'Original test',cv.CV_AUC_mean if field=='RepeatedCV' else ref.AUC)
    a['Change without side']=a.NoSide-a.Full
    a['Change without SMOTE']=a.NoSMOTE-a.Full
    html+='<h2>'+title+'</h2>'+display(a.reset_index())
html+='<h2>Full model stability by repeat</h2>'+display(rm[rm.Key.str.startswith('Full_')].pivot(index='Key',columns='Repeat',values='AUC').reset_index())
html+='<h2>Methods and interpretation</h2>'+''.join('<p><b>'+escape(k)+'</b> '+escape(v)+'</p>' for k,v in notes)+'</html>'
Path('Report.html').write_text(html,encoding='utf-8')
assert Path('Report.html').read_text(encoding='utf-8').count('<table')==4
print('Workbook and report verified')

