from predict import *
from freeze import verify
from scipy.stats import linregress
def summary(x,idx):
 x=np.asarray(x)
 return [x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])]
def evaluate(cohort):
 verify()
 df,data=inputs(cohort,'sealed')
 repeat(df,cohort,'sealed')
 df=df[df.valid]
 meta=pd.read_csv(out/(cohort+'meta.csv')).drop_duplicates('Subject').set_index('Subject')
 train,_=inputs(cohort); train=train[train.valid]
 rows=[]
 for sp,y in [('mt','AP'),('mt50','AP50'),('welch','AP')]:
  pred=pd.read_csv(out/(cohort+sp+'_pred.csv')).set_index('Subject')
  pred['Y11']=np.exp(np.log(df[y]).groupby(df.Subject).mean())
  pred['n11']=df.groupby('Subject').size().reindex(pred.index).fillna(0)
  pred=pred.join(meta[['Age','Height','Gender']])
  pred['n']=pred[['n11','minrep']].min(axis=1)
  pred['d']=abs(np.log(pred.Y11/pred.M6))-abs(np.log(pred.Y11/pred.M2))
  pred['interaction']=np.log(pred.Y11/pred.M2)
  pred.to_csv(out/(cohort+sp+'_paired.csv'))
  for subset in ['main','strict','extended','success']:
   if sp!='mt' and subset!='main':continue
   t=pred[pred.n>={'main':2,'success':2,'strict':3,'extended':1}[subset]]
   if subset=='success':t=t[t.reason=='ok']
   rng=np.random.default_rng(82711+(cohort=='P'))
   n=len(t);idx=rng.integers(0,n,(5000,n))
   row=[cohort,sp,subset,n,(t.reason!='ok').sum(),*summary(t.d,idx),*np.exp(summary(t.interaction,idx))]
   for model in ['M2','M6']:
    z=np.log(t[model]/t.Y11)
    row.extend([*summary(abs(z),idx),z.mean(),np.sqrt((z*z).mean()),linregress(np.log(t[model]),np.log(t.Y11)).slope,abs(t[model]-t.Y11).mean()])
   row.extend([abs(t.M1-t.Y11).mean(),(t.M1<=0).sum()])
   rows.append(row)
   if sp=='mt' and subset=='main':
    ml=pd.concat([train,df]);ml=np.log(ml.ML).groupby([ml.Subject,ml.C]).mean().unstack().loc[t.index]
    print('ML interaction',np.exp(summary(ml.C11+ml.C00-ml.C10-ml.C01,idx)))
    age=linregress(t.Age/10,t.interaction);print('Age',age)
    print('by condition',t[['Y00','Y10','Y01','Y11']].median())
    print('available vs missing',pred.groupby(pred.n>=2)[['Y00','Age']].agg(['count','mean']))
    print('precision',1.96*t.d.std()/np.sqrt(n))
    print('failure',t.reason.value_counts())
    if cohort=='H':nested(t)
    print('median loss',t[['loss00','loss10','loss01']].median())
 d=pd.DataFrame(rows,columns='db spectrum set n fallback delta lower upper ratio ratioLo ratioHi'.split()+[k+m for m in ['2','6'] for k in ['mae','lo','hi','bias','rmse','slope','mm']]+['mm1','nonpositive'])
 d.to_csv(out/(cohort+'evaluation.csv'),index=False)
 print(d.round(5).to_string(index=False))
def nested(t):
 from sklearn.model_selection import GridSearchCV,KFold
 from sklearn.preprocessing import StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 assert t.index.is_unique
 y=np.log(t.Y11.to_numpy())
 x=np.log(t[['Y00','Y10','Y01','M6']].to_numpy())
 pred=np.zeros((len(y),3));folds=np.zeros(len(y),int)
 for f,(a,b) in enumerate(KFold(5,shuffle=True,random_state=715).split(x)):
  pred[b,0]=y[a].mean();folds[b]=f
  for k in (3,4):
   model=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{'ridge__alpha':[.01,.1,1,10,100]},cv=KFold(4,shuffle=True,random_state=328),scoring='neg_mean_absolute_error')
   model.fit(x[a,:k],y[a]);pred[b,k-2]=model.predict(x[b,:k])
 print('nested MAEs',abs(pred-y[:,None]).mean(0))
 pd.DataFrame(np.c_[folds,y,pred],index=t.index,columns='fold logObserved mean ridge extended'.split()).to_csv(out/'nested.csv')
if __name__=='__main__':evaluate(sys.argv[1])
