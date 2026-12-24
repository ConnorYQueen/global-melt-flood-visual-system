import numpy as np,pandas as pd,pyreadr,geopandas as gp,glob,json
from scipy import ndimage as nd
from sklearn.metrics import roc_auc_score
m=dict(np.load('out/model.npz'));c=dict(np.load('out/clim.npz'));d=dict(np.load('out/terr.npz'));R,K=1800,3600
dom=m['dom'];F={k:m['f_'+k] for k in 'TCPLWMS'};H=m['H'];RK=m['RK']
lat=90-(np.arange(R)+.5)/10;lon=(np.arange(K)+.5)/10-180;wa=np.cos(np.radians(lat))[:,None]*np.ones((1,K))
x=pd.read_excel('val/hma.xlsx',header=1).iloc[:60];hma=x.iloc[:,[5,4,3,7]].values
g=gp.read_file(glob.glob('val/glba/**/*.shp',recursive=True)[0]);ak=np.c_[g.Lat,g.Long]
man=[('Huascarán 1970',-9.10,-77.63),('Kolka-Karmadon 2002',42.72,44.43),('Blatten 2025',46.40,7.83),('Piz Cengalo 2017',46.295,9.602),('Aoraki/Mt Cook 1991',-43.594,170.145),('Elliot Creek 2020',50.93,-124.72),('Taan Fiord 2015',60.18,-141.19),('Villa Santa Lucía 2017',-43.27,-72.45),('Marmolada 2022',46.435,11.86),('Mount Meager 2010',50.62,-123.50),('Mount Steller 2005',60.52,-143.09),('Joffre Peak 2019',50.35,-122.44)]
M=lambda A:nd.maximum_filter(np.where(dom,A,0),3)
ij=lambda la,lo:(np.clip(((90-np.asarray(la,float))*10).astype(int),0,R-1),np.clip(((np.asarray(lo,float)+180)*10).astype(int),0,K-1))
def auc(A,la,lo,box=None,uniq=True):
  B=M(A);i,j=ij(la,lo)
  if uniq:u=np.unique(np.c_[i,j],axis=0);i,j=u.T
  bg=dom.copy()
  if box:
    q=(lat[:,None]>=box[0])&(lat[:,None]<=box[1])&(lon>=box[2])&(lon<=box[3]);bg&=q
  bg[i,j]=False;b=B[bg];return round(float(roc_auc_score(np.r_[np.ones(len(i)),np.zeros(len(b))],np.r_[B[i,j],b],sample_weight=np.r_[np.ones(len(i)),wa[bg]])),3),len(i)
rel=d['rel'].astype(float)
S={'Global documented':(np.array([a[1] for a in man]),np.array([a[2] for a in man]),None),'HMA inventory':(hma[:,0].astype(float),hma[:,1].astype(float),(26,46,66,106)),'Glacier Bay':(ak[:,0],ak[:,1],(54,70,-165,-125))}
rec=np.array([('rehist' not in str(t)) for t in hma[:,2]]);S['HMA historical only']=(hma[rec,0].astype(float),hma[rec,1].astype(float),(26,46,66,106))
gl=next(iter(pyreadr.read_r('val/glofs.rds').values()));gl['la']=pd.to_numeric(gl.Latitude,errors='coerce');gl['lo']=pd.to_numeric(gl.Longitude,errors='coerce');gl=gl.dropna(subset=['la','lo']);S['GLOF sites']=(gl.la.values,gl.lo.values,None)
res={}
for k,(a,b,box) in S.items():
  res[k]=dict(H=auc(H,a,b,box),relief=auc(rel,a,b,box),Hglobal=auc(H,a,b)); print(k,res[k],{q:auc(F[q],a,b,box)[0] for q in F})
  rng=np.random.default_rng(1);i,j=ij(a,b);u=np.unique(np.c_[i,j],axis=0);bb=[auc(H,90-(u[q:=rng.integers(0,len(u),len(u)),0]+.5)/10,(u[q,1]+.5)/10-180,box,False)[0] for _ in range(100)];res[k]['ci']=np.percentile(bb,[2.5,97.5]).round(3).tolist();print(res[k]['ci'])
# percentiles
def pct(A,la,lo):
  B=M(A);i,j=ij(la,lo);v=B[i,j];b=B[dom];return round(100*float((wa[dom]*(b<v)).sum()/wa[dom].sum()),1)
for n,a,b in [('Langtang 2026',28.30,85.50)]+man: print(n,round(float(M(H)[ij(a,b)]),3),pct(H,a,b),pct(RK,a,b),int(M(m['E'])[ij(a,b)]))
# weights robustness
rng=np.random.default_rng(0);ks='TCPLWMS';w0=np.array([.25,.15,.2,.1,.1,.1,.1]);X=np.stack([np.log(.05+.95*F[k][dom]) for k in ks]);es=m['ES'][dom];w=wa[dom]
def top(v,p):
  o=np.argsort(-v);cs=np.cumsum(w[o])/w.sum();t=np.zeros(len(v),bool);t[o[cs<=p]]=1;return t
fr=np.zeros(X.shape[1]);frh=fr.copy();N=1000;lp=[];LI=np.where(np.where(dom.ravel())[0]==ij(28.30,85.50)[0]*K+ij(28.30,85.50)[1])[0][0]
from scipy.stats import spearmanr
sp=[]
for q in range(N):
  ww=rng.dirichlet(w0*20);h=np.exp(ww@X);rk=np.sqrt(h*es);fr+=top(rk,.1);frh+=top(h,.1);lp.append((w*(rk<rk[LI])).sum()/w.sum())
  if q<100: sp.append(spearmanr(h,H[dom])[0])
print('spearman',np.percentile(sp,[2.5,50]),'langtang risk pct',np.percentile(lp,[2.5,50,97.5]))
A=np.zeros((R,K),'f4');A[dom]=fr/N;B=np.zeros((R,K),'f4');B[dom]=frh/N
np.savez_compressed('out/rob.npz',fr=A,frh=B)
v=RK[dom];o=np.argsort(v);cs=np.cumsum(w[o])/w.sum();print('risk quantiles',{p:round(float(v[o][np.searchsorted(cs,p)]),3) for p in(.5,.75,.9,.95,.98)},'L',RK[ij(28.30,85.50)],m['E'][ij(28.3,85.5)]);print('robust share',(fr/N>.8).sum(),(top(v,.1)).sum(),((fr/N>.8)&top(v,.1)).sum())
qs={p:float(v[o][np.searchsorted(cs,p)]) for p in(.5,.75,.9,.95,.98)};res['q']=qs;AR=wa*123.6;res['dom_km2']=float(AR[dom].sum());T5=dom&(RK>=qs[.95]);res['ncell']=int(dom.sum())
json.dump(res,open('out/val.json','w'),default=str)
# ranges ranking
rg={'Central Himalaya (Nepal)':(27.3,30.4,80,88.2),'Western Himalaya (India)':(30,34.5,75.2,80),'Karakoram–Hindu Kush':(34.5,37.2,70,77.8),'Eastern Himalaya–Nyainqêntanglha':(27.3,31.5,88.2,98),'Hengduan Shan':(26,33,98,103),'Pamir–Alay':(37.2,40.2,68,76),'Tien Shan':(40.2,45,69,88),'Caucasus':(41,44.2,40,48.5),'European Alps':(43.8,47.8,5.5,14.5),'Tropical Andes (Peru–Bolivia)':(-18,-7,-79,-66),'Central Andes (Chile–Argentina)':(-37,-26,-72,-66),'Patagonia':(-56,-37,-76,-70),'Colombia–Ecuador Andes':(-3,12,-80,-70),'Alaska–Yukon coast':(56,64,-154,-132),'Coast & Cascade ranges':(45,56,-132,-120),'Southern Alps (NZ)':(-45.5,-42,166.5,172.5),'Kamchatka':(50,61,155,166),'Iran–E. Turkey':(36,41.5,38,53),'Altai–Sayan':(45,54,84,102),'Scandinavia':(59,71,4,25)}
out=[]
for k,(a,b,e,f) in rg.items():
  q=dom&(lat[:,None]>=a)&(lat[:,None]<=b)&(lon>=e)&(lon<=f)
  t=q&(RK>=np.quantile(RK[dom],.9));i=np.argmax(np.where(q,RK,0));i=np.unravel_index(i,(R,K))
  out.append((k,round(float(AR[q&T5].sum()/AR[T5].sum()*100),1),int((q&(RK>=RK[617,2655])).sum()),float(np.quantile(RK[q],.95)),float(np.quantile(H[q],.95)),float(A[i]),lat[i[0]],lon[i[1]],int(m['E'][i])))
print(pd.DataFrame(out,columns='name share5 nL R95 H95 rob lat lon E'.split()).sort_values('R95',ascending=False).round(3).to_string())

D=pd.DataFrame(out,columns='name share5 nL R95 H95 rob lat lon E'.split()).sort_values('share5',ascending=False);print(D.share5.sum(),D.nL.sum(),(RK>=RK[617,2655]).sum());D.to_json('out/ranges.json',orient='records')
