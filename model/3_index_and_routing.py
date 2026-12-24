import numpy as np,pandas as pd,rasterio,pyogrio,shapely,time,pickle,glob
from scipy import ndimage as nd
from sklearn.metrics import roc_auc_score
d=dict(np.load('out/terr.npz'));c=dict(np.load('out/clim.npz'));R,K=1800,3600
lat=90-(np.arange(R)+.5)/10;lon=(np.arange(K)+.5)/10-180
r=lambda x,a,b:np.clip((x-a)/(b-a),0,1)
n=np.maximum(d['n'],1);area=123.6*np.cos(np.radians(lat))[:,None]
F={}
F['T']=r(d['rel'].astype('f4'),800,3500)*(.5+.5*np.minimum(1,d['steep']/n/.25))
F['C']=1-np.exp(-c['gA']/(.05*area))
F['P']=np.minimum(1,d['pfs']/n/.25)
F['L']=r(-c['gmb'],0,1.0)*(c['gA']>1e-3)
F['W']=r(c['warm'],.1,.6)
F['M']=r(c['liqpk'],50,400)
F['S']=r(c['pga'],.05,.6)
dom=(d['steep']>0)&((d['pfs']>0)|(d['cold']>0)|(c['gA']>.05))
dom&=~np.load('out/gl.npy')
w0=dict(T=.25,C=.15,P=.20,L=.10,W=.10,M=.10,S=.10)
fl=.05
G=lambda w:np.exp(sum(w[k]*np.log(fl+(1-fl)*F[k]) for k in w))
H=np.where(dom,G(w0),0).astype('f4')
print('domain',dom.sum())
Z=np.load('out/Z.npy',mmap_mode='r');zl=np.load('out/lat.npy')
def zat(la,lo):
  y=np.clip(np.searchsorted(-zl,-la),0,len(zl)-1);x=np.clip(((lo+180)/360*32768).astype(int),0,32767);return np.asarray(Z[y,x]).astype('i4')
pr=rasterio.open('pop/wp.tif');pt=pr.transform;print(pr.shape,pt)
pop=np.load('out/pop.npy',mmap_mode='r');PH,PW=pop.shape
E=np.zeros((R,K),'f4');E100=np.zeros((R,K),'f4');lines=[]
LAM=50.
for reg in 'as si eu na ar sa au af'.split():
  t=time.time();f=pyogrio.read_dataframe(glob.glob(f'riv/{reg}/*.shp')[0],columns=['HYRIV_ID','NEXT_DOWN','LENGTH_KM','DIST_DN_KM','UPLAND_SKM'])
  g=f.geometry.values;b=shapely.bounds(g);mx=(b[:,0]+b[:,2])/2;my=(b[:,1]+b[:,3])/2
  i=np.clip(((90-my)*10).astype(int),0,R-1);j=np.clip(((mx+180)*10).astype(int),0,K-1);h=H[i,j]
  ids=f.HYRIV_ID.values;o=np.argsort(ids);nx=f.NEXT_DOWN.values;q=np.searchsorted(ids[o],nx);q=np.minimum(q,len(o)-1);nxt=np.where((nx>0)&(ids[o][q]==nx),o[q],-1)
  L=f.LENGTH_KM.values
  cur=np.where(h>0)[0];keep=np.zeros(len(f),bool);best=np.full(len(f),1e9);best[cur]=0;keep[cur]=1
  while len(cur):
    m=nxt[cur];dd=best[cur]+L[cur];ok=(m>=0)&(dd<250);m=m[ok];dd=dd[ok];ok=dd<best[m]-1e-6;m=m[ok];dd=dd[ok]
    np.minimum.at(best,m,dd);keep[m]=1;cur=np.unique(m)
  s=np.where(keep)[0]
  if not len(s):continue
  xy,gi=shapely.get_coordinates(g[s],return_index=True);
  cx=((xy[:,0]-pt.c)/pt.a).astype(int);cy=((xy[:,1]-pt.f)/pt.e).astype(int);vz=zat(xy[:,1],xy[:,0])
  P_,D_,G_=[],[],[]
  for dy in(-1,0,1):
    for dx in(-1,0,1):
      a=cx+dx;e=cy+dy;ok=(a>=0)&(a<PW)&(e>=0)&(e<PH);k=np.where(ok)[0];k=k[pop[e[k],a[k]]>.5]
      la=pt.f+(e[k]+.5)*pt.e;lo=pt.c+(a[k]+.5)*pt.a;k2=zat(la,lo)-vz[k]<=100
      k=k[k2];la=la[k2];lo=lo[k2];ds=np.hypot((lo-xy[k,0])*np.cos(np.radians(la)),la-xy[k,1])
      P_.append(e[k].astype('i8')*PW+a[k]);D_.append(ds);G_.append(gi[k])
  P_=np.concatenate(P_);D_=np.concatenate(D_);G_=np.concatenate(G_);u=np.lexsort((D_,P_));P_=P_[u];G_=G_[u];f1=np.r_[True,P_[1:]!=P_[:-1]] if len(P_) else np.array([],bool)
  p=np.zeros(len(f));np.add.at(p,s[G_[f1]],pop.ravel()[P_[f1]])
  od=s[np.argsort(f.DIST_DN_KM.values[s])];e=p.copy();ex=np.exp(-L/LAM);fh=h.astype(float).copy()
  for a in od:
    m=nxt[a]
    if m>=0 and keep[m]: e[a]+=ex[a]*e[m]
  for a in od[::-1]:
    m=nxt[a]
    if m>=0 and keep[m]: fh[m]=max(fh[m],fh[a]*ex[a])
  st=np.where(h>0)[0];np.maximum.at(E,(i[st],j[st]),e[st].astype('f4'))
  sel=s[(fh[s]>.42)&(f.UPLAND_SKM.values[s]>150)]
  for a in sel: lines.append((fh[a],p[a],e[a],shapely.get_coordinates(shapely.simplify(g[a],.01)).round(3).tolist()))
  print(reg,len(f),keep.sum(),len(sel),round(time.time()-t));del f,g
# fill cells without reach from neighbours
mm=nd.maximum_filter(E,3);E=np.where((E==0)&dom,mm,E)
ES=r(np.log10(E+1),2,5.5)
RK=np.where(dom,np.sqrt(H*ES),0).astype('f4')
np.savez_compressed('out/model.npz',H=H,E=E,ES=ES.astype('f4'),RK=RK,dom=dom,**{'f_'+k:v.astype('f4') for k,v in F.items()});pickle.dump(lines,open('out/lines.pkl','wb'))
