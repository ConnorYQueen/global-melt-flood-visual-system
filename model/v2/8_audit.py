"""Defensibility checks behind methods.html. Writes out/audit.json."""
import sys;sys.path.insert(0,'../v2');from lib import *
import numpy as np,pandas as pd,json,re,time
from scipy import stats
A={};rs=np.random.default_rng(11)
I=np.load('out/ml_in.npz');M=json.load(open('out/ml_meta.json'));E=pd.read_pickle('out/events.pkl');Z=I['Z'];rng=I['rng'];area=I['area'];post=np.load('out/post.npz');lam=np.load('out/lam.npy').astype(float);names=M['names'];nr=len(names)
big=E[(E.V>=1)&(E.y>=2000)&(E.y<=2025)].copy();big['y']=big.y.astype(int)
# 1 independence and trend of yearly counts
c=np.bincount(big.y-2000,minlength=26);D=c.var(ddof=1)/c.mean();sim=rs.poisson(c.mean(),(20000,26));p=(sim.var(1,ddof=1)/sim.mean(1)>=D).mean();yr=np.arange(26);cond=stats.binomtest(int(c[13:].sum()),int(c.sum()),.5).pvalue
A['years']=dict(c=c.tolist(),mean=c.mean(),disp=D,p_disp=float(p),first=int(c[:13].sum()),second=int(c[13:].sum()),p_split=cond);print(A['years'])
for s in('GFD','HMA','GLBA'): print(s,np.bincount(big[big.src==s].y-2000,minlength=26))
# without Alaska
b2=big[~big.r.isin([names.index('Alaska–Yukon coast')])];c2=np.bincount(b2.y-2000,minlength=26);print('no Alaska',c2,c2.var(ddof=1)/c2.mean())
# 2 volume tail
v=E[(E.V>=1)&(E.y>=1980)].V.values.astype(float);al=len(v)/np.log(v).sum()   # a truncated power law is tested and rejected, so runout uses the recorded volumes
def ll(a,v,H=500.): return len(v)*np.log(a/(1-H**-a))-(a+1)*np.log(v).sum()
v5=v[v<=500];g=np.linspace(.05,1.5,2000);L=np.array([ll(a,v5) for a in g]);at=g[L.argmax()];ci=g[L>L.max()-1.92];cdf=lambda x,a:(1-x**-a)/(1-500**-a);ks=stats.kstest(v5,lambda x:cdf(x,at)).statistic
ksb=[]
for _ in range(1000):
  u=rs.random(len(v5));w=(1-u*(1-500**-at))**(-1/at);Lb=[ll(a,w) for a in g[::10]];ab=g[::10][int(np.argmax(Lb))];ksb.append(stats.kstest(w,lambda x:cdf(x,ab)).statistic)
sv=np.sort(v);A['vol']=dict(n=len(v),n_over=int((v>500).sum()),alpha_trunc=float(at),ci=[float(ci[0]),float(ci[-1])],ks=float(ks),ks_p=float((np.array(ksb)>=ks).mean()),x=np.round(sv,2).tolist());print({k:x for k,x in A['vol'].items() if k!='x'},'max',v.max())
# 3 runout: leave-one-out prediction of each calibration event
import importlib.util
src=open('../v2/4_runout_fit.py').read().split("ln mu =")[0].rsplit('\n',2)[0].replace("print(d.round(3).to_string());","")
ns={};exec(src,ns);h=ns['h'];prof=ns['prof'];num=ns['num'];R=[]
for _,r in h.iterrows():
  V,L_=num(r.iloc[10]),num(r.iloc[11])
  if not(np.isfinite(V) and np.isfinite(L_)) or V>1000 or '>' in str(r.iloc[11]) or L_>60: continue
  s,z,*_=prof(float(r.iloc[5]),float(r.iloc[4]))
  if s[-1]<L_*900: continue
  mu=None
  for m in np.arange(.01,.9,.005):
    k,t=block(s,z,m,1000.,hflow(V))
    if s[k]<=L_*1000: mu=m;break
  if mu: R.append((V,L_,mu,s,z,str(r.iloc[6])[:40],'ice' in str(r.iloc[7]).lower()))
x=np.log10([r[0] for r in R]);y=np.log([r[2] for r in R]);n=len(R);out=[]
for i,(V,L_,mu,s,z,nm,ic) in enumerate(R):
  k=np.arange(n)!=i;S=[]
  for _ in range(400):
    q=rs.choice(np.where(k)[0],n-1);b,a=np.polyfit(x[q],y[q],1);bb,aa=np.polyfit(x[k],y[k],1);sd=np.std(y[k]-aa-bb*x[k],ddof=2)
    m=np.exp(a+b*np.log10(V)+sd*rs.standard_normal());kk,_=block(s,z,m,rs.uniform(500,2000),hflow(V));S.append(s[kk]/1000)
  S=np.array(S);out.append([nm,round(V,1),round(L_,1)]+[round(float(q),1) for q in np.percentile(S,[10,50,90])]+[float((S<=L_).mean())])
pit=np.array([o[-1] for o in out]);A['run']=dict(n=n,rows=out,cover80=float(((pit>=.1)&(pit<=.9)).mean()),med_err=float(np.median(np.abs(np.log([o[4]/o[2] for o in out])))),beyond=float((pit>.9).mean()),short=float((pit<.1).mean()));print('runout LOO',{k:v for k,v in A['run'].items() if k!='rows'})
# 4 coefficients
b=post['b'];A['coef']=[[k]+[round(float(q),2) for q in np.percentile(b[:,i],[5,50,95])] for i,k in enumerate(M['cols'])];print(A['coef'])
# 5 forward check of rates: refit on 2000-2012, count 2013-2025
import jax,jax.numpy as jnp,numpyro,numpyro.distributions as dist
from numpyro.infer import NUTS,MCMC
old=np.zeros(len(Z),int);old[E[E.y<=2012].c.unique()]=1;c1=np.bincount(big[big.y<=2012].r,minlength=nr);c2=np.bincount(big[big.y>2012].r,minlength=nr)
pos=np.where(old==1)[0];neg=rs.choice(np.where(old==0)[0],9000,replace=False);off=np.log(9000/(old==0).sum());ii=np.r_[pos,neg];Zi,ri,yi,Zj,rj,cj=map(jnp.array,(Z[ii],rng[ii],old[ii],Z,rng,c1))
def model(T=13.):
  tb=numpyro.sample('tb',dist.HalfNormal(.7));b=numpyro.sample('b',dist.Normal(0,tb).expand([Z.shape[1]]));a0=numpyro.sample('a0',dist.Normal(-6,2));tv=numpyro.sample('tv',dist.HalfNormal(1.));v=numpyro.sample('v',dist.Normal(0,1).expand([nr]))
  numpyro.sample('y',dist.BernoulliLogits(a0+tv*v[ri]+Zi@b-off),obs=yi);l0=numpyro.sample('l0',dist.Normal(-11,3));tu=numpyro.sample('tu',dist.HalfNormal(1.));u=numpyro.sample('u',dist.Normal(0,1).expand([nr]))
  e=jnp.exp(jnp.clip(Zj@b,-15,12));numpyro.sample('N',dist.Poisson(T*jnp.exp(l0+tu*u)*jnp.zeros(nr).at[rj].add(e)+1e-9),obs=cj)
t=time.time();mc=MCMC(NUTS(model,target_accept_prob=.9),num_warmup=500,num_samples=500,num_chains=2,chain_method='sequential',progress_bar=False);mc.run(jax.random.PRNGKey(1),extra_fields=('diverging',));s=mc.get_samples();print('fit s',time.time()-t,'div',int(mc.get_extra_fields()['diverging'].sum()),'rhat',max(float(np.max(v['r_hat'])) for v in numpyro.diagnostics.summary(mc.get_samples(group_by_chain=True)).values()))
B=np.asarray(s['b'])[::4];lr=np.asarray(s['l0'])[::4,None]+np.asarray(s['tu'])[::4,None]*np.asarray(s['u'])[::4];L2=np.exp(np.clip(Z@B.T,-15,12)+lr[:,rng].T)*13
new=big[big.y>2012];pr=lambda m:np.percentile(rs.poisson(np.maximum(m,1e-12)),[5,50,95])
A['fwd']=dict(total=[int(c2.sum())]+pr(np.repeat(L2.sum(0),40)).tolist(),ranges=[])
for r in range(nr): A['fwd']['ranges'].append([names[r],int(c1[r]),int(c2[r])]+pr(np.repeat(L2[rng==r].sum(0),40)).tolist())
m=np.median(L2,1);o=np.argsort(-m);cs=np.cumsum(area[o])/area.sum();rk=np.empty(len(o));rk[o]=cs;bins=[0,.01,.05,.2,1];A['fwd']['bins']=[]
for a_,b_ in zip(bins[:-1],bins[1:]):
  q=(rk>a_)&(rk<=b_);A['fwd']['bins'].append([a_,b_,int(q[new.c.values].sum())]+pr(np.repeat(L2[q].sum(0),40)).tolist())
print(A['fwd']);# 6 capture curve (fit to 2012, score later cells) and what each ingredient is worth (whole ranges held out)
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score
y=I['y'];gl=np.expm1(Z[:,2]*M['sd'][2]+M['mu'][2])>.05;fresh=np.setdiff1d(E[E.y>2012].c.unique(),np.where(old)[0]);C=M['cols'];K=dict(C=.3,max_iter=500,class_weight='balanced')
def cap(F):
  f=LR(**K).fit(F,old).decision_function(F);o=np.argsort(-f);k=np.empty(len(o));k[o]=np.cumsum(area[o])/area.sum();return np.sort(k[fresh]).round(5).tolist()
def held(F):
  s=np.zeros(len(y))
  for r in range(nr):
    t=rng==r
    if t.any(): s[t]=LR(**K).fit(F[~t],y[~t]).decision_function(F[t])
  return float(roc_auc_score(y[gl],s[gl],sample_weight=np.where(y[gl]==1,1,area[gl])))
A['cap']=dict(full=cap(Z),relief=cap(Z[:,[0]]));fu=held(Z);A['abl']=dict(full=fu,drop=[[c,held(np.delete(Z,i,1))] for i,c in enumerate(C)],alone=[[c,held(Z[:,[i]])] for i,c in enumerate(C)]);print(A['abl'],[np.mean(np.array(v)<=.1) for v in A['cap'].values()])
json.dump(A,open('out/audit.json','w'),default=float)
