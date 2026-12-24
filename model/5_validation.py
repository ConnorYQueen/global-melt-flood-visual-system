import pandas as pd,numpy as np,json
from scipy import ndimage as nd
from sklearn.metrics import roc_auc_score
m=dict(np.load('out/model.npz'));c=dict(np.load('out/clim.npz'));d=dict(np.load('out/terr.npz'));R,K=1800,3600
dom=m['dom'];lat=90-(np.arange(R)+.5)/10;lon=(np.arange(K)+.5)/10-180;wa=np.cos(np.radians(lat))[:,None]*np.ones((1,K))
x=pd.concat([v.assign(sheet=k) for k,v in pd.read_excel('val/GF_glacier_breakoff_database.xlsx',sheet_name=None).items() if k!='References'],ignore_index=True)
print(x.hazard_type.value_counts().to_dict(),x.year.min(),x.year.max(),x.large.value_counts().to_dict())
x['la']=pd.to_numeric(x.lat,errors='coerce');x['lo']=pd.to_numeric(x.lon,errors='coerce');x=x.dropna(subset=['la','lo'])
MX=lambda A:nd.maximum_filter(np.where(dom,A,0),3)
F={'Full hazard index':m['H'],'Terrain relief only':d['rel'].astype(float),'Steep-relief factor':m['f_T'],'Glacier ice present':m['f_C'],'Permafrost near thaw':m['f_P'],'Glacier thinning':m['f_L'],'Air-temperature trend':m['f_W'],'Peak melt + rain':m['f_M'],'Seismic shaking':m['f_S']}
B={k:MX(v) for k,v in F.items()};rng=np.random.default_rng(3)
def pts(q): return np.unique(np.c_[((90-q.la)*10).astype(int),((q.lo+180)*10).astype(int)],axis=0)
def near(u,km=150):
  g=np.zeros((R,K),bool)
  for i,j in u:
    dy=int(km/11.1)+1;la=lat[i];dx=int(km/(11.1*np.cos(np.radians(la))))+1
    yy=np.arange(max(0,i-dy),min(R,i+dy+1));xx=np.arange(j-dx,j+dx+1);q=np.hypot((yy-i)[:,None]*11.12,(xx-j)*11.12*np.cos(np.radians(la)))<=km
    g[np.ix_(yy,xx%K)]|=q
  return g
def run(u,bg):
  bg=bg.copy();bg[u[:,0],u[:,1]]=False;o={}
  for k,b in B.items():
    p=b[u[:,0],u[:,1]];n=b[bg];w=wa[bg];f=lambda p:roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n],sample_weight=np.r_[np.ones(len(p)),w])
    o[k]=[round(float(f(p)),3)]
    if k in('Full hazard index','Terrain relief only'): o[k]+=np.percentile([f(p[rng.integers(0,len(p),len(p))]) for _ in range(200)],[2.5,97.5]).round(3).tolist()
  return o
S={'all':x,'rock-ice':x[x.hazard_type.astype(str).str.contains('ock')]};S['Asia']=x[x.sheet=='Asia'];S['Europe']=x[x.sheet=='Europe'];S['Americas+NZ']=x[x.sheet.str.contains('America')]
out={}
for k,q in S.items():
  u=pts(q);h=B['Full hazard index'][u[:,0],u[:,1]];b=B['Full hazard index'][dom];thr={}
  o=np.argsort(-b);cs=np.cumsum(wa[dom][o])/wa[dom].sum();cap={p:round(float((h>=b[o][np.searchsorted(cs,p)]).mean()),2) for p in(.05,.1,.2)}
  out[k]=dict(n=len(u),events=len(q),world=run(u,dom),local=run(u,dom&near(u)&(c['gA']>.05)),capture=cap,outside=int((h==0).sum()));print(k,json.dumps(out[k]))
json.dump(out,open('out/val2.json','w'))
def cl(s): 
  s=str(s);return '' if s=='nan' else s
e=[]
for gid,q in x.groupby('glacier_id'):
  r=q.sort_values('year').iloc[-1];ys=pd.to_numeric(q.year,errors='coerce').dropna().astype(int);e.append([round(float(r.la),3),round(float(r.lo),3),cl(r.glacier_name) or cl(r.event_name),(f'{ys.min()}–{ys.max()}' if ys.nunique()>1 else str(ys.min())) if len(ys) else '',len(q),cl(r.hazard_type)])
json.dump(e,open('../../assets/events.json','w'),ensure_ascii=False,separators=(',',':'));print(len(e),e[:3])
