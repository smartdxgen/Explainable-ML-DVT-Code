import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import sys, hashlib, shutil, datetime, re, warnings, json, importlib.metadata as md
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root = Path(__file__).resolve().parents[1]
out = root / 'outputs' / 'sensitivity'
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
orig = root / 'outputs' / 'baseline'
from baseline import (load_and_clean, normalize_binary_target, TARGET, prepare_features_with_explicit_schema,
                      train_test_split, get_models, make_preprocessor, SMOTE, clone, StratifiedKFold)
import pandas as pd, numpy as np
def snapshot():
    return {str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
            for folder in ('data','outputs/baseline') for f in (root/folder).glob('*.xlsx')}
manifest=out/'source_hashes.json'
manifest.write_text(json.dumps(snapshot(), indent=2))
packages='numpy pandas openpyxl scipy scikit-learn imbalanced-learn catboost xgboost'.split()
Path('requirements.txt').write_text(''.join(f'{p}=={md.version(p)}\n' for p in packages))
Path('runtime.txt').write_text(sys.version)
df=load_and_clean(root/'data/DVT_Barzanouni.xlsx')
y=normalize_binary_target(df[TARGET])
x,c,k,_=prepare_features_with_explicit_schema(df)
u,v,b,h=train_test_split(x,y,test_size=.20,stratify=y,random_state=42)

saved=pd.read_excel(orig/'Table_Test_Predictions_7Models.xlsx')
assert np.array_equal(v.index,saved.RowIndex) and np.array_equal(h,saved.TrueLabel)
assert len(u)==190 and len(c)==28 and len(k)==51 and not set(u.index)&set(v.index)
models=get_models()
sym=['Leg_Swelling','Leg_Pain']
assert not x[sym].isna().any().any()
def task(args):
    repeat,fold,train,test=args
    yy=y.loc[train];z=y.loc[test]
    p=pd.DataFrame(dict(Repeat=repeat,Fold=fold,RowIndex=test,Truth=z.values))
    for variant in ['Full','NoSide','NoSMOTE','Symptoms']:
        cols=[i for i in k if variant!='NoSide' or i not in ['Leg_Right','Leg_Left']]
        if variant=='Symptoms':
            X=x.loc[train,sym];V=x.loc[test,sym]
            p['Score']=V.sum(axis=1).values
        else:
            prep=make_preprocessor(c,cols)
            X=prep.fit_transform(x.loc[train],yy);V=prep.transform(x.loc[test])
        labels=yy
        if variant in ['Full','NoSide']:
            X,labels=SMOTE(random_state=42).fit_resample(X,yy)
        for name,m in models.items():
            if variant=='Symptoms' and name!='LogisticRegression':continue
            fitted=clone(m).fit(X,labels)
            key=variant+'_'+name
            p[key]=fitted.predict_proba(V)[:,1]
            p[key+'_class']=fitted.predict(V).astype(int)
    return p
jobs=[(0,0,u.index,v.index)]
for repeat in range(1,6):
    for fold,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=41+repeat).split(u,b),1):
        jobs.append((repeat,fold,u.index[i],u.index[j]))
with ThreadPoolExecutor(max_workers=4) as pool:
    pieces=[]
    for i,p in enumerate(pool.map(task,jobs)):
        print('Completed',i+1,'of',len(jobs),flush=True)
        pieces.append(p)
        if i==0:p.to_csv('holdout.csv',index=False)
pd.concat(pieces[1:]).to_csv('cv_predictions.csv',index=False)
assert snapshot()==json.loads(manifest.read_text())
print('Source hashes verified')

