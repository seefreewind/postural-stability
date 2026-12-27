from model import *
import sys
def inputs(cohort,part='inputs'):
 df=pd.read_csv(out/(cohort+part+'.csv'))
 data=np.load(out/(cohort+part+'.npz'))
 return df,data
def icc(x):
 x=np.log(x);r=x.shape[1]
 between=r*x.mean(1).var(ddof=1);within=x.var(axis=1,ddof=1).mean()
 return [(between-within)/(between+(r-1)*within),np.sqrt(within),np.sqrt(np.exp(within)-1)]
def repeat(df,cohort,part):
 result=[]
 for c,q in df[df.valid].groupby('C'):
  arr=np.array([g.AP.to_numpy() for _,g in q.groupby('Subject') if len(g)==3])
  result.append([c,len(arr),*icc(arr)])
 pd.DataFrame(result,columns='C n ICC1 withinLogSD CV'.split()).to_csv(out/(cohort+part+'ICC.csv'),index=False)
def prediction(cohort):
 df,data=inputs(cohort)
 meta=pd.read_csv(out/(cohort+'meta.csv')).set_index('Subject')
 repeat(df,cohort,'inputs')
 for var,sp,T in [('AP','mt',60),('AP50','mt50',50),('AP','welch',60)]:
  rows=[]
  for i,g in df[df.valid].groupby('Subject'):
   ids=[g[g.C==condition].index for condition in ['C00','C10','C01']]
   if min(map(len,ids))==0:continue
   Y=[np.exp(np.log(df.loc[ix,var]).mean()) for ix in ids]
   S=[data[sp][ix].mean(0) for ix in ids]
   h=.55*meta.loc[i].Height.iloc[0]
   m1=Y[1]+Y[2]-Y[0]
   pred=predict(Y,S,h,T)
   rows.append([i,min(map(len,ids)),*Y,m1,*pred])
  r=pd.DataFrame(rows,columns='Subject minrep Y00 Y10 Y01 M1 M2 M6 reason K11 D11'.split()+[v+c for c in ['00','10','01'] for v in ['K','D','margin','loss']])
  print(cohort,sp,len(r),r.reason.value_counts(),r[['K00','D00','K10','D10','K01','D01','loss00','loss01','M2','M6']].median())
  r.to_csv(out/(cohort+sp+'_pred.csv'),index=False)
if __name__=='__main__':prediction(sys.argv[1])
