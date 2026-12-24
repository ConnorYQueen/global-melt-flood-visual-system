import sys;sys.path.insert(0,'../v2');from lib import *;import pandas as pd,json,glob,geopandas as gp,rasterio,rasterio.features as rf,time
from rasterio.transform import Affine
from scipy.spatial import cKDTree
I=np.load('out/ml_in.npz');M=json.load(open('out/ml_meta.json'));L=np.load('out/lam.npy');lat,lon,area,rg=I['lat'],I['lon'],I['area'],I['rng'];names=M['names']
E=np.load('out/model.npz')['E'][I['di'],I['dj']];med=np.median(L,1);score=med*E
U=lambda a,o:(lambda a,o:np.c_[np.cos(a)*np.cos(o),np.cos(a)*np.sin(o),np.sin(a)])(np.radians(np.atleast_1d(a)),np.radians(np.atleast_1d(o)))
XY=U(lat,lon);T=cKDTree(XY)
force=[(28.282,85.525),(46.405,7.846),(30.3765,79.7325),(42.74,44.473),(-9.12,-77.61),(45.862,6.83),(27.99,86.9),(60.293,-140.931),(29.80,94.95),(38.985,70.71),(-43.6,170.14),(36.0,-0)]
ch=[];FN={0:'Langtang',1:'Blatten (Birch Glacier)',2:'Chamoli (Ronti Peak)',3:'Kolka–Karmadon',4:'Huascarán',5:'Mont Blanc',7:'Mount Saint Elias',8:'Sedongpu–Gyala Peri',9:'Vanj valley'}
def ok(k,d): return all(np.linalg.norm(XY[k]-XY[c])*6371>d for c in ch)
for a,o in force[:-1]:
  d,k=T.query(U(a,o)[0]);nb=T.query_ball_point(U(a,o)[0],9/6371);ch.append(k if not nb else nb[int(np.argmin(np.linalg.norm(XY[nb]-U(a,o)[0],axis=1)))])
cnt=np.bincount(rg[ch],minlength=len(names))
for r in range(21):   # best two in every named range, then by score
  o=np.where(rg==r)[0];o=o[np.argsort(-score[o])]
  for k in o:
    if cnt[r]>=2: break
    if ok(k,45): ch.append(k);cnt[r]+=1
for k in np.argsort(-score):
  if len(ch)>=72: break
  if cnt[rg[k]]<8 and rg[k]<21 and ok(k,45): ch.append(k);cnt[rg[k]]+=1
print(len(ch),dict(zip(names,cnt)))
gn=pd.read_csv('geo/gn.tsv',sep='\t',header=None,names='name asc la lo cl code cc pop elev dem'.split(),quoting=3,low_memory=False);pk=gn[gn.code.isin(['MT','PK','VLC'])].reset_index(drop=True);gl=gn[gn.code=='GLCR'].reset_index(drop=True);pp=gn[gn.cl=='P'].reset_index(drop=True)
tp=cKDTree(U(pk.la,pk.lo));tq=cKDTree(U(pp.la,pp.lo));
cn=gp.read_file('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson').set_index('ISO_A2_EH').ADMIN.to_dict()
ev=pd.read_pickle('out/events.pkl');VR=ev[(ev.V>=1)&(ev.y>=1980)].V.values.astype(float);te=cKDTree(U(ev.la,ev.lo))
reg=pd.read_hdf('oggm/rgi.h5').reset_index();gxy=cKDTree(U(reg.CenLat,reg.CenLon));poly={}
def shp(r):
  if r not in poly: poly[r]=gp.read_file(glob.glob(f'geo/rgi/{r}/*.shp')[0]);poly[r]['g']=poly[r].geometry;
  return poly[r]
pop=np.load('out/pop.npy',mmap_mode='r');pr=rasterio.open('pop/wp.tif').transform
def popat(la,lo): return pop[np.clip(((la-pr.f)/pr.e).astype(int),0,pop.shape[0]-1),np.clip(((lo-pr.c)/pr.a).astype(int),0,pop.shape[1]-1)].astype(float)
RO=json.load(open('out/runout.json'));bs=np.array(RO['boot']);rs=np.random.default_rng(5);out=[];os.makedirs('../site_out/terrain',exist_ok=True)
for q,k in enumerate(ch):
  a0,o0=lat[k],lon[k]
  if q<len(force)-1: a0,o0=force[q]
  mp=40075.017*math.cos(math.radians(a0))/(N*256);half=int(24/mp);z,x0,y0,m=patch(a0,o0,half);n=z.shape[0]
  ids=gxy.query_ball_point(U(a0,o0)[0],36/6371);r_=reg.iloc[ids];ice=np.zeros((n,n),np.int32);gid=[]
  if len(ids):
    o1=r_.O1Region.astype(str).str.zfill(2).mode()[0];sh=shp(o1);ll_=ll(np.array([x0,x0+n]),np.array([y0,y0+n]));g=sh.cx[ll_[1][0]:ll_[1][1],ll_[0][1]:ll_[0][0]]
    if len(g):
      import shapely
      f=lambda c:np.c_[(c[:,0]+180)/360*N*256-x0,(1-np.arcsinh(np.tan(np.radians(c[:,1])))/np.pi)/2*N*256-y0]
      ge=shapely.transform(g.geometry.values,f);ice=rf.rasterize(((s,i+1) for i,s in enumerate(ge)),out_shape=(n,n),transform=Affine.identity());gid=g.RGIId.tolist()
  gy,gx=np.gradient(z,m);sl=np.degrees(np.arctan(np.hypot(gx,gy)));ii,jj=np.mgrid[:n,:n];rr=np.hypot(ii-half,jj-half)*m/1000
  near=cv2.dilate((ice>0).astype(np.uint8),np.ones((5,5),np.uint8))>0;R0=(1.5 if q in FN and q!=4 else 2.5) if q<len(force)-1 else 6.
  fz,par=flood(z);loc=cv2.erode(z,np.ones((41,41)));drop=z-loc
  w=np.where((rr<R0)&(sl>32)&(near|(len(gid)==0)),drop*np.clip((sl-28)/25,0,1),0)
  if w.max()<=0: w=np.where(rr<R0,drop*(sl>25),0)
  si,sj=np.unravel_index(np.argmax(w),w.shape);p=route(z,par,si,sj);
  # stop at patch edge margin
  d=np.r_[0,np.cumsum(np.hypot(np.diff(p[:,0]),np.diff(p[:,1])))]*m;zz=smooth(z[p[:,0],p[:,1]]);pla,plo=ll(p[:,1]+x0+.5,p[:,0]+y0+.5)
  # people within about 1 km of the path and less than 60 m above it
  P=np.zeros(len(p));seen=set();W3=max(1,int(1000/m))
  gi=((pla-pr.f)/pr.e).astype(int);gj=((plo-pr.c)/pr.a).astype(int)
  for t in range(len(p)):
    for a in(-1,0,1):
      for b in(-1,0,1):
        c=(gi[t]+a,gj[t]+b)
        if c in seen: continue
        seen.add(c);v=float(pop[c]) if 0<=c[0]<pop.shape[0] and 0<=c[1]<pop.shape[1] else 0
        if v>0:
          la_,lo_=pr.f+(c[0]+.5)*pr.e,pr.c+(c[1]+.5)*pr.a;X_,Y_=px(la_,lo_);yi,xi=int(Y_-y0),int(X_-x0)
          if 0<=yi<n and 0<=xi<n and z[yi,xi]-zz[t]<120: P[t]+=v
  C=np.cumsum(P);first=lambda v:(float(d[np.argmax(C>=v)]) if C[-1]>=v else None)
  # runout Monte Carlo: volumes resampled from recorded failures of at least 1 million m3 since 1980, friction from calibration
  st=np.linspace(0,len(d)-1,min(len(d),900)).astype(int);s,zs,Ps=d[st],zz[st],C[st];nm=1500;Rk=np.zeros(nm);Pk=np.zeros(nm)
  Vm=np.clip(rs.choice(VR,nm)*np.exp(.1*rs.standard_normal(nm)),1,1000)  # recorded volumes, resampled
  for t in range(nm):
    bb=bs[rs.integers(len(bs))];mu=np.exp(bb[1]+bb[0]*np.log10(Vm[t])+RO['sd']*rs.standard_normal());kk,_=block(s,zs,mu,rs.uniform(500,2000),hflow(Vm[t]));Rk[t]=s[kk]/1000;Pk[t]=Ps[kk]
  sims=[]
  for V in(1,10,100):
    mu=math.exp(RO['a']+RO['b']*math.log10(V));kk,tt=block(s,zs,mu,1000.,hflow(V));sims.append(dict(V=V,L=round(s[kk]/1000,1),t=[round(float(v)) for v in tt[:kk+1:max(1,kk//60)]]+[round(float(tt[kk]))],s=[round(v/1000,2) for v in s[:kk+1:max(1,kk//60)]]+[round(s[kk]/1000,2)],melt=round(2700*V*1e6*9.81*(zs[0]-zs[kk])/334000/1e9,1)))
  # hazard within 20 km
  nb=np.array(T.query_ball_point(U(a0,o0)[0],20/6371));lam=L[nb].sum(0);cell=L[T.query(U(a0,o0)[0])[1]]
  t1=pk.iloc[tp.query_ball_point(U(*ll(sj+x0,si+y0))[0],7/6371)];nme=None
  if len(t1): 
    e_=pd.to_numeric(t1.elev,errors='coerce').fillna(pd.to_numeric(t1.dem,errors='coerce'));nme=t1.iloc[int(np.argmax(e_.values))]
  near_n=''
  if nme is None:
    t2=pk.iloc[tp.query_ball_point(U(a0,o0)[0],25/6371)]
    if len(t2): nme=t2.iloc[int(np.argmin(np.linalg.norm(U(t2.la,t2.lo)-U(a0,o0)[0],axis=1)))];near_n='Near '
  v=pp.iloc[tq.query_ball_point(U(a0,o0)[0],45/6371)];towns=[]
  pt=cKDTree(U(pla,plo));dd,kk=pt.query(U(v.la,v.lo));zv=[z[min(n-1,max(0,int(px(a,b)[1]-y0))),min(n-1,max(0,int(px(a,b)[0]-x0)))] for a,b in zip(v.la,v.lo)]
  for (nm_,po,a,b),di_,ki,zv_ in zip(v[['asc','pop','la','lo']].values,dd,kk,zv):
    if di_*6371<1.5 and zv_-zz[ki]<150: towns.append([str(nm_),round(d[ki]/1000,1),int(float(po) if po==po else 0),round(float(a),4),round(float(b),4),ki])
  towns.sort(key=lambda x:x[1]);keep=[];
  for x in towns[:2]+sorted(towns,key=lambda x:-x[2]):
    if all(abs(x[1]-y[1])>1.5 for y in keep) and len(keep)<5: keep.append(x)
  keep.sort(key=lambda x:x[1]);reach=[[str(x[0]),float(x[1]),x[2],round(float((Rk>=x[1]).mean()),3)] for x in keep]
  near_e=ev.iloc[te.query_ball_point(U(a0,o0)[0],20/6371)];pe=[[str(e.name_ if hasattr(e,'name_') else e['name'])[:46],None if e.y!=e.y else int(e.y),None if e.V!=e.V else round(float(e.V),1),str(e.typ)] for _,e in near_e.sort_values('y',ascending=False).head(8).iterrows()]
  cc=(nme.cc if nme is not None else (v.cc.mode()[0] if len(v) else ''));slug_=FN.get(q) or (near_n+str(nme['name']) if nme is not None else ('Above '+keep[0][0] if keep else f'{names[rg[k]]} {abs(a0):.2f}°{"N" if a0>0 else "S"} {abs(o0):.2f}°{"E" if o0>0 else "W"}'))
  # terrain tile: 192 px, height (16 bit) + ice order
  S=192;ex=min(half,int(max(9000,min(18000,1.15*max(4000,np.percentile(Rk,80)*1000)))/m));mi,mj=si,sj;tgt=p[min(len(p)-1,np.searchsorted(d,min(d[-1],np.percentile(Rk,70)*1000)))];ci,cj=(si+tgt[0])//2,(sj+tgt[1])//2;ci=int(np.clip(ci,ex,n-1-ex));cj=int(np.clip(cj,ex,n-1-ex))
  sub=z[ci-ex:ci+ex+1,cj-ex:cj+ex+1];hz=cv2.resize(sub,(S,S),interpolation=cv2.INTER_AREA);ic=ice[ci-ex:ci+ex+1,cj-ex:cj+ex+1];pc=np.zeros(ic.shape,np.float32)
  for g_ in np.unique(ic[ic>0]): q_=ic==g_;pc[q_]=1+253*(np.argsort(np.argsort(sub[q_]))/max(1,q_.sum()-1))
  ics=cv2.resize(pc,(S,S),interpolation=cv2.INTER_NEAREST);lo_=float(hz.min());e16=np.clip((hz-lo_)*10,0,65535).astype(np.uint16);cv2.imwrite(f'../site_out/terrain/{q}.png',np.dstack([ics.astype(np.uint8),(e16&255).astype(np.uint8),(e16>>8).astype(np.uint8)]))
  uv=[[round(float((x[1]-(cj-ex))/(2*ex)),4),round(float((x[0]-(ci-ex))/(2*ex)),4)] for x in p[st[::max(1,len(st)//260)]]];us=[round(float(x)/1000,2) for x in d[st[::max(1,len(st)//260)]]];zp=[int(x) for x in zz[st[::max(1,len(st)//260)]]]
  gsel=reg.iloc[[i for i in ids if np.linalg.norm(U(reg.CenLat.values[i],reg.CenLon.values[i])[0]-U(a0,o0)[0])*6371<12]];gsel=gsel.sort_values('Area',ascending=False).head(25)
  out.append(dict(i=q,name=slug_,cc=cn.get(cc,cc),lat=round(float(a0),3),lon=round(float(o0),3),range=names[rg[k]],r=int(rg[k]),k=int(T.query(U(a0,o0)[0])[1]),nb=nb.tolist(),lam=np.percentile(lam,[5,50,95]).tolist(),cell=np.percentile(cell,[5,50,95]).tolist(),src=[round(float(x),4) for x in ll(sj+x0,si+y0)],z0=int(z[si,sj]),slope=int(sl[si,sj]),R=[round(float(x),1) for x in np.percentile(Rk,[10,50,90])],reach=reach,p100=first(100),p1000=first(1000),popd=[int(C[np.searchsorted(d,x*1000).clip(0,len(C)-1)]) for x in(5,10,20)],hitany=round(float((Pk>=100).mean()),3),epop=float(Pk.mean()),sims=sims,past=pe,npast=len(near_e),km=round(2*ex*m/1000,1),zmin=lo_,uv=uv,us=us,zp=zp,gl=gsel.iloc[:,0].tolist() if 'RGIId' not in gsel else gsel.RGIId.tolist(),gla=round(float(gsel.Area.sum()),1),o1=str(gsel.O1Region.mode()[0]).zfill(2) if len(gsel) else ''))
  print(q,slug_,cn.get(cc,cc),names[rg[k]][:16],'z',int(z[si,sj]),'lam',np.round(np.percentile(lam,50),5),'R',out[-1]['R'],'hit',out[-1]['hitany'],reach[:3],flush=True)
json.dump(out,open('out/loc.json','w'))
