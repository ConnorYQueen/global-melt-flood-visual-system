import sys;sys.path.insert(0,'../v2');from lib import *;import pandas as pd,json,re
h=pd.read_excel('val/hma.xlsx',header=1).iloc[:60];rows=[]
num=lambda s:(lambda q:np.mean([float(a) for a in q]) if q else np.nan)(re.findall(r'\d+\.?\d*',str(s)))
def prof(la,lo,half=230):
  z,x0,y0,m=patch(la,lo,half);f,par=flood(z);p=route(z,par,half,half);d=np.hypot(np.diff(p[:,0]),np.diff(p[:,1]))*m;s=np.r_[0,np.cumsum(d)];return s,smooth(z[p[:,0],p[:,1]]),p,x0,y0
for _,r in h.iterrows():
  V,L=num(r.iloc[10]),num(r.iloc[11]);ic='ice' in str(r.iloc[7]).lower()
  if not(np.isfinite(V) and np.isfinite(L)) or V>1000 or '>' in str(r.iloc[11]) or L>60: continue
  s,z,*_=prof(float(r.iloc[5]),float(r.iloc[4]));
  if s[-1]<L*900 : continue
  best=None
  for mu in np.arange(.01,.9,.005):
    k,t=block(s,z,mu,1000.,hflow(V))
    if s[k]<=L*1000: best=mu;break
  k=np.argmin(abs(s-L*1000));rows.append((V,L,best,(z[0]-z[k])/(L*1000),ic,str(r.iloc[6])[:30]))
d=pd.DataFrame(rows,columns='V L mu HL ice name'.split());print(d.round(3).to_string());d=d.dropna()
x=np.log10(d.V);b,a=np.polyfit(x,np.log(d.mu),1);sd=np.std(np.log(d.mu)-a-b*x,ddof=2);print('ln mu =',a,'+',b,'log10V, sd',sd,'n',len(d))
rs=np.random.default_rng(0);bs=[]
for _ in range(400):
  q=rs.integers(0,len(d),len(d))
  if d.V.values[q].std()>0: bs.append(np.polyfit(x.values[q],np.log(d.mu.values[q]),1))
bs=np.array(bs);print('slope CI',np.percentile(bs[:,0],[2.5,97.5]))
json.dump(dict(a=a,b=b,sd=sd,n=len(d),boot=bs[:200].tolist()),open('out/runout.json','w'))
# Langtang hindcast: not in the calibration
P=json.load(open('out/prof2.json'));P=np.array(P,float);s=P[:,0]*1000;z=smooth(P[:,1],3);si=np.arange(0,s[-1],100.);zi=np.interp(si,s,z)
for V in(100.,):
  R=[];T=[]
  for _ in range(4000):
    bb=bs[rs.integers(len(bs))];mu=np.exp(bb[1]+bb[0]*np.log10(V)+sd*rs.standard_normal());xi=rs.uniform(500,2000);k,t=block(si,zi,mu,xi,hflow(V));R.append(si[k]/1000);i=206
    if k>=i:T.append(t[i]/60)
  print('Langtang V',V,'reach km pct',np.percentile(R,[5,50,95]),'P(border 20.6km)',np.mean(np.array(R)>=20.6),'arrival min',np.percentile(T,[5,50,95]) if T else None)
