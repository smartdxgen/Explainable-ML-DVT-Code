from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
d=Path(__file__).resolve().parents[1]
out=d/'outputs'/'descriptive'
out.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_excel(next((d/'outputs'/'baseline').glob('*'+n+'*.xlsx')))
a=pd.read_excel(d/'data/DVT_Barzanouni.xlsx')
y=a.DVT_Outcome
schema=read('Schema')
names=schema.Feature.tolist()
cont=set(schema.query("ExpectedType=='continuous'").Feature)
assert len(cont)==28 and len(names)==79 and set(names)==set(a.columns[:-1]) and not schema.ValuesCoercedToMissing.sum()
tr,te=train_test_split(a.index,test_size=.2,stratify=y,random_state=42)
pred=read('Predictions')
assert np.array_equal(te,pred.RowIndex) and np.array_equal(y.loc[te],pred.TrueLabel)
groups={'All':a,'Train':a.loc[tr],'Test':a.loc[te],'DVT+':a[y==1],'DVT-':a[y==0]}
detail=[]; tests=[];summ={};miss={}
def count(n,N):return f'{n} ({100*n/N:.1f}%)'
def fmt(x):return '—' if pd.isna(x) else '< 0.001' if x<.001 else f'{x:.3f}'
for v in names:
 b=v in cont
 summ[v]=[];miss[v]=[]
 for g,frame in groups.items():
  s=frame[v].dropna();n=len(s);m=len(frame)-n
  if not b:assert set(s.unique())<={0,1}
  summ[v].append(f'{s.mean():.2f} ± {s.std():.2f}' if b else count(int(s.sum()),n))
  miss[v].append(count(m,len(frame)))
  detail.append([v,g,len(frame),n,m,m/len(frame)]+([None,None,None,s.mean(),s.std(),s.min(),*s.quantile([.25,.5,.75]),s.max()] if b else [int((s==0).sum()),int(s.sum()),s.mean()]+[None]*7))
 e=np.nan
 if b:
  p=ref=stats.ttest_ind(*(groups[g][v].dropna() for g in ['DVT+','DVT-']),equal_var=False).pvalue;method="Welch's t"
 elif a[v].nunique()==1:
  p=ref=np.nan;method='Constant'
 else:
  z=pd.crosstab(y,a[v]).values
  res=stats.chi2_contingency(z,correction=False);e=res.expected_freq.min();ref=res.pvalue
  p=stats.fisher_exact(z).pvalue if e<5 else ref
  method="Fisher exact" if e<5 else "Pearson χ²"
 tests.append([v,method,e,p,ref])
T=pd.DataFrame(tests,columns=['Variable','Test','Min expected','p','Pearson plan p']).set_index('Variable')
for k in ['','Pearson plan ']:
 ps=T[k+'p'].dropna();assert len(ps)==77
 q=stats.false_discovery_control(ps,method='bh')
 check=ps.sort_values()*77/np.arange(1,78)
 assert np.allclose(q,check[::-1].cummin()[::-1].clip(upper=1).loc[ps.index])
 T.loc[ps.index,k+'q']=q
T=T[['Test','Min expected','p','q','Pearson plan p','Pearson plan q']]
S=pd.DataFrame.from_dict(summ,orient='index',columns=groups.keys())
S.index.name='Variable'
S['p']=T.p.map(fmt);S['q']=T.q.map(fmt);S['Method']=T.Test
M=pd.DataFrame.from_dict(miss,orient='index',columns=groups.keys());M.index.name='Variable'
D=pd.DataFrame(detail,columns=['Variable','Group','N','Observed','Missing','Missing %','Count 0','Count 1','% coded 1','Mean','Sample SD','Min','Q1','Median','Q3','Max'])
sel=['Age','BMI','Trauma','Surgery_Lower_Limb','Recent_Surgery','Leg_Pain','Leg_Tenderness','Leg_Swelling','Leg_Size_Diff']
one=S.loc[sel,['All','DVT+','DVT-','p','q']].copy()

for name,table in [('S1',S),('Table_1',one),('Tests',T),('Missing',M),('Details',D)]:
    table.to_csv(out/(name+'.csv'),encoding='utf-8-sig',index=name!='Details')
print('Descriptive tables written to',out)
