"""Multi-level model. Level 1: physics outputs and terrain per cell. Level 2: cells nested in mountain ranges
(partial pooling of range effects). Level 3: range counts of large (>=1 million m3) failures 2000-2025 tie the scale to a yearly rate."""
import numpy as np,pandas as pd,geopandas as gp,glob,json,re,time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
R,K=1800,3600
m=dict(np.load('out/model.npz'));c=dict(np.load('out/clim.npz'));d=dict(np.load('out/terr.npz'));g=dict(np.load('out/geo.npz'));p=np.load('out/phys.npy')
dom=m['dom']&(p[...,0]>0);di,dj=np.where(dom);lat=90-(di+.5)/10;lon=(dj+.5)/10-180;area=123.6*np.cos(np.radians(lat))
RG=json.load(open('../v2/ranges.json'));rng_=np.full(len(di),-1);names=list(RG)
for k,(a,b,e,f) in enumerate(RG.values()): q=(lat>=a)&(lat<=b)&(lon>=e)&(lon<=f)&(rng_<0);rng_[q]=k
oth={'Other North America':(lon<-50)&(lat>12),'Other South America':(lon<-30)&(lat<=12),'Other Europe and Africa':(lon>=-30)&(lon<60)&(lat<66),'Arctic islands':(lat>=66)&(lon<100),'Other Asia':(lon>=60)&(lat>0),'Other':np.ones(len(lon),bool)}
for n,q in oth.items():
  q=q&(rng_<0)
  if q.any(): rng_[q]=len(names);names.append(n)
P=p[dom];steep=P[:,1]/P[:,0]
X=pd.DataFrame({'relief':d['rel'][dom]/1000.,'steep40':P[:,2]/P[:,0],'ice':np.log1p(c['gA'][dom]),'thinning':np.clip(-c['gmb'][dom],-.5,2)*(c['gA'][dom]>1e-3),
 'bond_loss':np.sqrt(P[:,5]/P[:,0]),'bond_warm':np.sqrt(np.maximum(P[:,6]-P[:,5],0)/P[:,0]),'shaking':np.log(g['shake'][dom]+.01),'fault':np.log(g['fault'][dom]+5),
 'weak_rock':sum(g['l_'+k][dom] for k in('ss','sm','su','sc','ev')),'water':np.log(c['liqpk'][dom]+10),'warming':c['warm'][dom]})
mu,sd=X.mean(),X.std();Z=((X-mu)/sd).clip(-4,4).values.astype(np.float32);cols=list(X)
idx=-np.ones((R,K),int);idx[di,dj]=np.arange(len(di))
def cell(la,lo):
  i=np.floor((90-np.asarray(la,float))*10+1e-6).astype(int);j=np.floor((np.asarray(lo,float)+180)*10+1e-6).astype(int);r=idx[i,j].copy()
  for t in np.where(r<0)[0]:
    w=idx[max(0,i[t]-1):i[t]+2,max(0,j[t]-1):j[t]+2].ravel();w=w[w>=0]
    if len(w): r[t]=w[np.argmax(X.relief.values[w])]
  return r
# events
x=pd.concat([v.assign(src='GFD') for k,v in pd.read_excel('val/GF_glacier_breakoff_database.xlsx',sheet_name=None).items() if k!='References'],ignore_index=True)
V=pd.to_numeric(x.total_volume,errors='coerce').fillna(pd.to_numeric(x.initial_volume,errors='coerce'));A=pd.DataFrame(dict(la=pd.to_numeric(x.lat),lo=pd.to_numeric(x.lon),y=pd.to_numeric(x.year,errors='coerce'),V=V,name=x.event_name,typ=x.hazard_type,src='GFD',gid=x.glacier_id))
h=pd.read_excel('val/hma.xlsx',header=1).iloc[:60];rows=[]
for _,r in h.iterrows():
  ys=[int(s) for s in re.findall(r'(?:19|20)\d\d',str(r.iloc[3]))];v=pd.to_numeric(str(r.iloc[10]).split('~')[0].strip('>'),errors='coerce')
  for yy in ys or [np.nan]: rows.append(dict(la=float(r.iloc[5]),lo=float(r.iloc[4]),y=yy,V=v,name=str(r.iloc[6])[:60],typ=r.iloc[7],src='HMA',gid=''))
gb=gp.read_file(glob.glob('val/glba/**/*.shp',recursive=True)[0]);B=pd.DataFrame(dict(la=gb.Lat,lo=gb.Long,y=gb.Image_Year,V=(gb.Area_km2*1e6/20)**1.5/1e6,name='Glacier Bay rock avalanche',typ='Rock avalanche',src='GLBA',gid=''))
E=pd.concat([A,pd.DataFrame(rows),B],ignore_index=True);E[['la','lo','y','V']]=E[['la','lo','y','V']].apply(pd.to_numeric,errors='coerce');E=E.dropna(subset=['la','lo']);E['c']=cell(E.la.values,E.lo.values);print('events',len(E),'outside',(E.c<0).sum());E=E[E.c>=0]
E=E.sort_values('src');k=(E.la.round(1).astype(str)+E.lo.round(1).astype(str)+E.y.fillna(-1).astype(int).astype(str));dup=k.duplicated()&(E.src=='HMA');E=E[~dup];E['r']=rng_[E.c]
big=E[(E.V>=1)&(E.y>=2000)&(E.y<=2025)];cnt=np.bincount(big.r,minlength=len(names));print('large 2000-25:',len(big),dict(zip(names,cnt)))
y=np.zeros(len(di),int);y[E.c.unique()]=1;print('cells with a failure',y.sum())
# --- frequentist tests: leave whole ranges out, and forward in time, scored on exact cells
def fitpred(tr,te,ycol,F): 
  q=LogisticRegression(C=.3,max_iter=500,class_weight='balanced').fit(F[tr],ycol[tr]);return q.decision_function(F[te])
rel=Z[:,[0]];gl=c['gA'][dom]>.05;res={}
S={'full':Z,'no_climate':Z[:,[i for i,k in enumerate(cols) if k not in('bond_loss','bond_warm','thinning','water','warming')]],'relief':rel}
def auc(s,yy,msk): return float(roc_auc_score(yy[msk],s[msk],sample_weight=np.where(yy[msk]==1,1,area[msk])))
for n,F in S.items():
  s=np.zeros(len(y))
  for r in range(len(names)):
    te=rng_==r
    if te.sum(): 
      o=fitpred(~te,te,y,F);s[te]=o
  w=[(r,auc(s,y,(rng_==r)&gl),y[(rng_==r)].sum()) for r in range(len(names)) if y[(rng_==r)&gl].sum()>=5]
  rock=np.zeros(len(y),int);rr=E[E.typ.astype(str).str.contains('ock')&(E.V.isna()|(E.V>=1))].c.unique();rock[rr]=1
  W=sum(a*k for _,a,k in w)/sum(k for *_,k in w);wr=[(auc(s,rock,(rng_==r)&gl&((y==0)|(rock==1))),rock[(rng_==r)&gl].sum()) for r in range(len(names)) if rock[(rng_==r)&gl].sum()>=3]
  res[n]=dict(world=auc(s,y,np.ones(len(y),bool)),glacier=auc(s,y,gl),within_range=W,rock_within=sum(a*k for a,k in wr)/sum(k for _,k in wr),n_rock=int(sum(k for _,k in wr)),by=[(names[r],round(a,2),int(k)) for r,a,k in w])
  if n=='full': SC=s
  print(n,{k:round(v,3) for k,v in res[n].items() if isinstance(v,float)},res[n]['by'])
# forward in time
old=np.zeros(len(y),int);old[E[(E.y<=2012)].c.unique()]=1;new=np.setdiff1d(E[(E.y>2012)].c.unique(),np.where(old)[0]);al=np.ones(len(y),bool)
for n,F in S.items():
  s=fitpred(al,al,old,F);o=np.argsort(-s);cs=np.cumsum(area[o])/area.sum();rk=np.empty(len(o));rk[o]=cs;res[n]['forward']={'n':int(len(new)),'top10':float((rk[new]<=.1).mean()),'top20':float((rk[new]<=.2).mean())};print('forward',n,res[n]['forward'])
lang=cell([28.282],[85.525])[0];blat=cell([46.402],[7.839])[0]
np.savez('out/ml_in.npz',Z=Z,rng=rng_,y=y,cnt=cnt,area=area,di=di,dj=dj,lat=lat,lon=lon);json.dump(dict(names=names,cols=cols,mu=mu.tolist(),sd=sd.tolist(),res=res),open('out/ml_meta.json','w'),default=float);E.to_pickle('out/events.pkl')
import jax,jax.numpy as jnp,numpyro,numpyro.distributions as dist
from numpyro.infer import NUTS,MCMC
numpyro.set_host_device_count(1);rs=np.random.default_rng(1);pos=np.where(y==1)[0];neg=rs.choice(np.where(y==0)[0],9000,replace=False);off=np.log(9000/(y==0).sum())
ii=np.r_[pos,neg];Zi=jnp.array(Z[ii]);ri=jnp.array(rng_[ii]);yi=jnp.array(y[ii]);Zj=jnp.array(Z);rj=jnp.array(rng_);nr=len(names);cj=jnp.array(cnt);T=26.
def model():
  tb=numpyro.sample('tb',dist.HalfNormal(.7));b=numpyro.sample('b',dist.Normal(0,tb).expand([Z.shape[1]]))
  a0=numpyro.sample('a0',dist.Normal(-6,2));tv=numpyro.sample('tv',dist.HalfNormal(1.));v=numpyro.sample('v',dist.Normal(0,1).expand([nr]))
  numpyro.sample('y',dist.BernoulliLogits(a0+tv*v[ri]+Zi@b-off),obs=yi)
  l0=numpyro.sample('l0',dist.Normal(-11,3));tu=numpyro.sample('tu',dist.HalfNormal(1.));u=numpyro.sample('u',dist.Normal(0,1).expand([nr]))
  e=jnp.exp(jnp.clip(Zj@b,-15,12));s=jnp.zeros(nr).at[rj].add(e);numpyro.sample('N',dist.Poisson(T*jnp.exp(l0+tu*u)*s+1e-9),obs=cj)
t=time.time();mc=MCMC(NUTS(model,target_accept_prob=.9),num_warmup=500,num_samples=500,num_chains=2,chain_method='sequential',progress_bar=False);mc.run(jax.random.PRNGKey(0));mc.print_summary();s=mc.get_samples();print(time.time()-t)
np.savez('out/post.npz',**{k:np.asarray(v) for k,v in s.items()})
B=np.asarray(s['b'])[::4];lr=np.asarray(s['l0']+0)[::4,None]+np.asarray(s['tu'])[::4,None]*np.asarray(s['u'])[::4]
L=np.exp(np.clip(Z@B.T,-15,12)+lr[:,rng_].T).astype(np.float32);np.save('out/lam.npy',L);q=np.percentile(L,[5,50,95],axis=1);print('global rate/yr',np.percentile(L.sum(0),[5,50,95]),'Langtang cell/yr',q[:,lang],'Blatten',q[:,blat],'rank L',(area*(q[1]>q[1][lang])).sum()/area.sum(),(area*(q[1]>q[1][blat])).sum()/area.sum())
