"""Future rates by location and for the globe. Everything here is a scenario calculation, not a forecast.
rate(t) = sum over cells of rate_now * exp(b_ice*change in ice term) * (weak share at t / weak share now)^g; both exponents are unknown:
h ~ U(0,1) scales the ice term (0: walls stay as prone after the ice has gone; 1: failures need ice, as the glacier-based catalogue implies), g ~ U(0,1.3), from no response to the top of the 90% range that the fitted thaw term implies across places."""
import numpy as np,json,cv2,pandas as pd,csv
from scipy.spatial import cKDTree
I=np.load('out/ml_in.npz');M=json.load(open('out/ml_meta.json'));lam=np.load('out/lam.npy').astype(float);post=np.load('out/post.npz');B=post['b'][::4]
di,dj,lat,lon,area=I['di'],I['dj'],I['lat'],I['lon'],I['area'];c=np.load('out/clim.npz');P=np.load('out/phys.npy',mmap_mode='r')[di,dj];warm=c['warm'][di,dj];gA=c['gA'][di,dj]
S=(P[:,5:11]/P[:,[0]]).astype(float);eps=.01;LS=np.log(S+eps)-np.log(S[:,[0]]+eps)
amp=np.clip(warm/.19,.7,2.5)   # local trend over global land+ocean trend 1980-2024, about 0.19 C per decade (Berkeley Earth)
Y=np.arange(2025,2101,5);T0=1.4   # AR6 table SPM.1 period midpoints, relative to 1850-1900
SS={'ssp126':[1.4,1.5,1.7,1.8,1.8],'ssp245':[1.4,1.5,2.0,2.7,2.85],'ssp585':[1.4,1.6,2.4,4.4,4.95]};SX=[2025,2030,2050,2090,2100];dG={k:np.interp(Y,SX,v)-T0 for k,v in SS.items()}
def lsat(ix,d): # log ratio of weak share at local warming d
  x=np.clip(d*amp[ix],0,5);i=np.minimum(x.astype(int),4);f=x-i;n=np.arange(len(ix));L=LS[ix];return L[n,i]*(1-f)+L[n,i+1]*f
D=np.load('out/og.npy',allow_pickle=True).item();G=['MPI-ESM1-2-HR','GFDL-ESM4','MRI-ESM2-0','EC-Earth3','CESM2'];yi=np.arange(2025,2101,5)-2000
loc=json.load(open('out/loc.json'));rs=np.random.default_rng(3);nd=lam.shape[1];bi=M['cols'].index('ice');sdi=M['sd'][bi];g_=rs.uniform(0,1.3,nd);h_=rs.uniform(0,1,nd);gc=rs.integers(0,5,nd)
for l in loc:
  ix=np.array(l['nb']);l['fut']={};l['gfut']={}
  for s in SS:
    A=[];V=[]
    for g in G:
      q=[D[(x,g,s)] for x in l['gl'] if (x,g,s) in D]
      if q: a=np.nansum([w[0] for w in q],0);v=np.nansum([w[1] for w in q],0);A.append(np.interp(yi,np.arange(len(a)),a)/max(a[25],1));V.append(np.interp(yi,np.arange(len(v)),v)/max(v[25],1))
    if len(A)==0: A=V=[np.ones(len(Y))]*5
    A=np.array(A);V=np.array(V);l['gfut'][s]=dict(a=np.round(np.median(A,0),3).tolist(),lo=np.round(A.min(0),3).tolist(),hi=np.round(A.max(0),3).tolist(),v=np.round(np.median(V,0),3).tolist())
    R=np.zeros((len(Y),3));Th=[];Ic=[]
    for t in range(len(Y)):
      ls=lsat(ix,dG[s][t]);fa=A[gc%len(A),t];ic=np.array([h_[d]*B[d,bi]*(np.log1p(gA[ix]*fa[d])-np.log1p(gA[ix]))/sdi for d in range(nd)]).T
      base=lam[ix];w=base/base.sum(0);r=(base*np.exp(ic+ls[:,None]*g_[None])).sum(0);R[t]=np.percentile(r,[5,50,95]);Th.append(float(np.median((w*np.exp(ls[:,None]*g_[None])).sum(0))));Ic.append(float(np.median((w*np.exp(ic)).sum(0))))
    l['fut'][s]=dict(r=[[float(f'{x:.3g}') for x in q] for q in R],th=np.round(Th,3).tolist(),ic=np.round(Ic,3).tolist())
  # what each assumption does to the 10-year chance in 2100 and 2050, middle pathway unless stated
  a5=np.array(l['gfut']['ssp245']['a']);l['tor']={}
  def one(s,t,h,g,fa,qq=50):
    ls=lsat(ix,dG[s][t]);ic=h*np.median(B[:,bi])*(np.log1p(gA[ix]*fa)-np.log1p(gA[ix]))/sdi;return float(1-np.exp(-10*np.percentile((lam[ix]*np.exp(ic+ls*g)[:,None]).sum(0),qq)))
  for t in(5,15):
    G_=lambda s,k:l['gfut'][s][k][t];m=G_('ssp245','a');y_=str(int(Y[t]));l['tor'][y_]=dict(now=one('ssp245',0,0,0,1.),mid=one('ssp245',t,.5,.65,m),rate=[one('ssp245',t,.5,.65,m,5),one('ssp245',t,.5,.65,m,95)],ice=[one('ssp245',t,1,.65,m),one('ssp245',t,0,.65,m)],thaw=[one('ssp245',t,.5,0,m),one('ssp245',t,.5,1.3,m)],path=[one('ssp126',t,.5,.65,G_('ssp126','a')),one('ssp585',t,.5,.65,G_('ssp585','a'))],glac=[one('ssp245',t,.5,.65,G_('ssp245','lo')),one('ssp245',t,.5,.65,G_('ssp245','hi'))])
    l['tor'][y_]={k:(round(v,5) if isinstance(v,float) else [round(q,5) for q in v]) for k,v in l['tor'][y_].items()}
  w=np.median(lam[ix],1);w/=w.sum();l['weak']=[round(float((S[ix]*w[:,None]).sum(0)[k]),3) for k in range(6)];l['amp']=round(float((amp[ix]*w).sum()),2);l['warm']=round(float((warm[ix]*w).sum()),2)
  k=l['k'];l['rank']=round(float(area[np.median(lam,1)>np.median(lam[k])].sum()/area.sum()*100),1)
  p=P[k];l['marst']=round(float(p[3]/max(p[1],1)),1) if p[1]>0 else None;l['steep']=round(float(p[1]/p[0]*100),1)
  geo=np.load('out/geo.npz') if 'geo' not in globals() else geo;i,j=di[k],dj[k];l['fault']=round(float(geo['fault'][i,j]),1);l['shk']=round(float(geo['shake'][i,j]),2);l['shky']=int(geo['shake_y'][i,j]) if geo['shake_y'][i,j]>0 else None;l['shkm']=round(float(geo['shake_m'][i,j]),1)
  lx={a[2:]:float(geo[a][i,j]) for a in geo.files if a.startswith('l_')};l['lith']=[[a,round(v*100)] for a,v in sorted(lx.items(),key=lambda q:-q[1])[:2] if v>.05];l['zs']=round(float(c['zs'][i,j]));l['gmb']=round(float(c['gmb'][i,j]),2);l['maat']=round(float(c['maat'][i,j]),1)
json.dump(loc,open('out/loc2.json','w'))
for q in(0,1,2,3): l=loc[q];print(l['name'],'P30 now',1-np.exp(-30*np.array(l['fut']['ssp245']['r'][0])),{s:(l['fut'][s]['r'][5][1],l['fut'][s]['r'][-1],l['fut'][s]['th'][-1],l['fut'][s]['ic'][-1],l['gfut'][s]['a'][-1]) for s in SS},l['lith'],l['marst'])
r=np.array([[l['fut'][s]['r'][-1][1]/l['fut'][s]['r'][0][1] for s in SS] for l in loc]);print('2100/2025 ratio median',np.median(r,0),'min',r.min(0),'max',r.max(0),'any growing',[(l['name'],s,max(l['gfut'][s]['a'])) for l in loc for s in SS if max(l['gfut'][s]['a'])>1.02][:12])
# --- globe layers
E=np.load('out/model.npz')['E'][di,dj];med=np.median(lam,1)/area*100;lh=np.log10(med);lr=lh+np.log10(E+1);o=np.load('out/geo.npz')
q=lambda x:[float(np.quantile(x,1)) if False else None]
def wq(x,ps): o_=np.argsort(-x);cs=np.cumsum(area[o_])/area.sum();return [float(x[o_][np.searchsorted(cs,p)]) for p in ps]
br=wq(lr,[.25,.1,.05,.02]);bh=wq(lh,[.25,.1,.05,.02]);print('breaks risk',br,'haz',bh,lh.min(),lh.max(),lr.min(),lr.max())
reg=pd.read_hdf('oggm/rgi.h5');u=lambda a,o:np.c_[np.cos(np.radians(a))*np.cos(np.radians(o)),np.cos(np.radians(a))*np.sin(np.radians(o)),np.sin(np.radians(a))]
kk=cKDTree(u(reg.CenLat.values,reg.CenLon.values)).query(u(lat,lon))[1];O1=reg.O1Region.astype(int).values[kk]
def enc(v,lo,hi):
  a=np.zeros((1800,3600),np.uint8);a[di,dj]=(np.clip((v-lo)/(hi-lo),0,1)*254+1).round();return a
A='../site_out/';cv2.imwrite(A+'la.png',np.dstack([enc(np.log10(E+1),0,6),enc(lh,-9,-2),enc(lr,-8,4)]))
cv2.imwrite(A+'le.png',np.dstack([enc(amp,0,3),enc(LS[:,4],0,3),enc(LS[:,2],0,3)]))   # R log ratio at +2, G at +4, B local amplification
bI=float(np.median(post['b'][:,bi]))/sdi;z=np.zeros((1800,3600),np.uint8);z[di,dj]=O1;frac=np.zeros((1800,3600),np.uint8)
ci=np.exp(np.percentile(np.log(lam),95,axis=1)-np.percentile(np.log(lam),5,axis=1));cv2.imwrite(A+'lf.png',np.dstack([enc(S[:,0],0,.3),enc(np.log1p(gA),0,5),z]))  # R region, G ice term, B weak share now
cv2.imwrite(A+'lg.png',np.dstack([enc(np.log10(ci),0,2),enc(o['shake'][di,dj],0,1),enc(np.log10(o['fault'][di,dj]+1),0,3)])) # R fault, G past shaking, B 90% range factor
reg_={}
RR=[]
top=lr>=br[2]
for r in range(21):
  q=I['rng']==r;v=lr*q-99*(~q);k=int(np.argmax(v));RR.append(dict(name=M['names'][r],share5=round(float(area[q&top].sum()/area[top].sum()*100),1),rate=[round(float(x),3) for x in np.percentile(lam[q].sum(0),[5,50,95])],obs=int(I['cnt'][r]),lat=round(float(lat[k]),2),lon=round(float(lon[k]),2)))
RR.sort(key=lambda x:-x['share5']);json.dump(RR,open('out/rr.json','w'));print([(x['name'],x['share5'],x['rate'],x['obs']) for x in RR])
keep=[]
for l in loc:
  x={k:l[k] for k in 'i name cc lat lon range lam cell src z0 slope R reach p100 popd hitany sims past npast km zmin uv us zp gla fut gfut weak amp warm rank steep fault shk shky shkm lith gmb maat zs tor'.split()};n=len(x['uv'])
  st=max(1,n//150);x['uv']=x['uv'][::st];x['us']=x['us'][::st];x['zp']=x['zp'][::st];keep.append(x)
json.dump(keep,open('../site_out/loc.json','w'),ensure_ascii=False,separators=(',',':'),default=float)
for s in SS:
  for r_ in range(1,20):
    t=pd.read_csv(f'og/{r_:02d}_{s}.csv',index_col=0);t=t[[x for x in t.columns if x.upper() in [g.upper() for g in G]]].median(axis=1);v=np.interp(Y,t.index,t.values)/np.interp(2025,t.index,t.values);reg_.setdefault(s,[]).append(np.round(v,3).tolist())
json.dump(dict(Y=Y.tolist(),dG={k:np.round(v,3).tolist() for k,v in dG.items()},reg=reg_,bI=bI,br=br,bh=bh,sm=dict(n=int(len(di)))),open(A+'fut.json','w'))
import rasterio
from rasterio.transform import from_origin
LY=[('rate_ge1Mm3_per_year_per_cell_median',np.median(lam,1)),('rate_p05',np.percentile(lam,5,axis=1)),('rate_p95',np.percentile(lam,95,axis=1)),('expected_people_exposed_index_log10',lr),('share_steep_ground_ice_bond_loss_now',S[:,0])]+[(f'share_steep_ground_ice_bond_loss_plus{k}C',S[:,k]) for k in range(1,6)]+[('local_over_global_warming',amp),('fault_distance_km',o['fault'][di,dj]),('strongest_past_shaking_g',o['shake'][di,dj])]
import os;os.makedirs(A+'downloads',exist_ok=True)
with rasterio.open(A+'downloads/fitted_model_0p1deg.tif','w',driver='GTiff',width=3600,height=1800,count=len(LY),dtype='float32',crs='EPSG:4326',transform=from_origin(-180,90,.1,.1),nodata=np.nan,compress='deflate',predictor=3) as w:
  for n,(k,v) in enumerate(LY,1): a=np.full((1800,3600),np.nan,np.float32);a[di,dj]=v;w.write(a,n);w.set_band_description(n,k)
rw=[]
for l in loc:
  x=dict(id=l['i'],name=l['name'],country=l['cc'],range=l['range'],lat=l['lat'],lon=l['lon'],runout_km_p10=l['R'][0],runout_km_p50=l['R'][1],runout_km_p90=l['R'][2],glacier_km2=l['gla'])
  for s in SS:
    for y in(2025,2050,2100):
      for q,nm in enumerate(('p05','p50','p95')): x[f'rate20km_{s}_{y}_{nm}']=l['fut'][s]['r'][(y-2025)//5][q]
    x[f'glacier_area_frac_{s}_2050']=l['gfut'][s]['a'][5];x[f'glacier_area_frac_{s}_2100']=l['gfut'][s]['a'][15]
  rw.append(x)
pd.DataFrame(rw).to_csv(A+'downloads/locations.csv',index=False)
print({s:[v[-1] for v in reg_[s]] for s in SS},'bI',bI)
