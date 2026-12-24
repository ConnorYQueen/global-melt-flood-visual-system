"""Lithology (GLiM, Hartmann & Moosdorf 2012), distance to active faults (GEM GAF-DB, Styron & Pagani 2020),
strongest estimated shaking since 1900: USGS catalogue, simplified Boore et al. 2014 rock-site median, rupture length from Wells & Coppersmith 1994."""
import numpy as np,pyogrio,glob,json,pandas as pd,rasterio.features as rf,pyproj
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
R,K=1800,3600
g=glob.glob('geo/glim/*.gdb')[0];inf=pyogrio.read_info(g);N=inf['features'];crs=inf['crs'];b=inf['total_bounds'];res=2500.;print(N,inf['fields'],b)
W=int((b[2]-b[0])/res)+2;H=int((b[3]-b[1])/res)+2;tr=from_origin(b[0],b[3],res,res);A=np.zeros((H,W),np.uint8);codes={}
for s in range(0,N,60000):
  f=pyogrio.read_dataframe(g,columns=['xx'],skip_features=s,max_features=60000);c=f['xx'].map(lambda v:codes.setdefault(v,len(codes)+1)).values
  ok=~(f.geometry.isna()|f.geometry.is_empty).values;rf.rasterize(zip(f.geometry.values[ok],c[ok]),out=A,transform=tr);del f
print(codes)
lat=90-(np.arange(R*2)+.5)/20;lon=(np.arange(K*2)+.5)/20-180
T=pyproj.Transformer.from_crs('EPSG:4326',crs,always_xy=True);L=np.zeros((R*2,K*2),np.uint8)
for i in range(R*2):
  x,y=T.transform(lon,np.full(K*2,lat[i]));q=(np.array(x)-b[0])/res;p=(b[3]-np.array(y))/res;ok=np.isfinite(q)&np.isfinite(p)&(q>=0)&(q<W)&(p>=0)&(p<H);L[i,ok]=A[p[ok].astype(int),q[ok].astype(int)]
lit={k:(L==v).reshape(R,2,K,2).mean((1,3)).astype(np.float32) for k,v in codes.items()}
la=90-(np.arange(R)+.5)/10;lo=(np.arange(K)+.5)/10-180
M=np.zeros((R,K),np.uint8);F=json.load(open('geo/faults.geojson'))['features'];rf.rasterize([(x['geometry'],1) for x in F if x['geometry']],out=M,transform=from_origin(-180,90,.1,.1),all_touched=True)
def xyz(a,o): a,o=np.radians(a),np.radians(o);return np.c_[np.cos(a)*np.cos(o),np.cos(a)*np.sin(o),np.sin(a)]
dom=np.load('out/model.npz')['dom'];di,dj=np.where(dom);X=xyz(la[di],lo[dj]);fi,fj=np.where(M>0)
d,_=cKDTree(xyz(la[fi],lo[fj])).query(X);fd=np.full((R,K),np.nan,np.float32);fd[di,dj]=d*6371
e=pd.read_csv('geo/eq.csv').dropna(subset=['mag']);E=xyz(e.latitude.values,e.longitude.values);t=cKDTree(E);mag=e.mag.values;dep=np.nan_to_num(e.depth.values,nan=15);yr=e.time.str[:4].astype(int).values
def pgaf(m,r):
  dm=np.minimum(m,99)-5.5;FE=np.where(m<=5.5,.4473+1.4856*0+1.4856*dm*0+.05053*0+dm*1.4856*0,.4473)
  FE=.4473+np.where(m<=5.5,.05053*0+ .05053*dm-.1662*dm**2, 0*dm)  # hinge magnitude 5.5
  rr=np.sqrt(r*r+4.5**2);return np.exp(FE+(-1.134+.1917*(m-4.5))*np.log(rr)-.008088*(rr-1))
s=np.zeros(len(X),np.float32);ys=np.zeros(len(X),np.int16);ml=np.zeros(len(X),np.float32)
for k,nb in enumerate(t.query_ball_point(X,250/6371)):
  if nb:
    nb=np.array(nb);de=np.linalg.norm(E[nb]-X[k],axis=1)*6371;Lr=10**(-2.44+.59*mag[nb]);rj=np.maximum(0,de-.35*Lr);r=np.sqrt(rj**2+np.maximum(dep[nb]-10,0)**2);q=pgaf(mag[nb],r);j=np.argmax(q);s[k]=q[j];ys[k]=yr[nb[j]];ml[k]=mag[nb[j]]
G=lambda v,t:(lambda a:(a.__setitem__((di,dj),v),a)[1])(np.zeros((R,K),t))
sh,sy,sm=G(s,np.float32),G(ys,np.int16),G(ml,np.float32)
np.savez_compressed('out/geo.npz',fault=fd,shake=sh,shake_y=sy,shake_m=sm,**{'l_'+k.strip():v for k,v in lit.items()})
i,j=617,2655;print({k:float(v[i,j]) for k,v in lit.items() if v[i,j]>0},fd[i,j],sh[i,j],sy[i,j],sm[i,j]);print({k:round(float(v[dom].mean()),3) for k,v in lit.items()})
