import numpy as np,rasterio,pandas as pd,xarray as xr,time
from scipy import ndimage as nd
exec(open('../1_terrain.py').read().split("T=rd(")[0].split("def rd(p):")[1].join(["def rd(p):",""]))
d=dict(np.load('out/terr.npz'));R,K=1800,3600
lat=90-(np.arange(R)+.5)/10;lon=(np.arange(K)+.5)/10-180
zs=np.where(d['zw']>0,d['ze']/np.maximum(d['zw'],1e-9),0)
yy,xx=np.meshgrid((90-lat)*12-.5,(lon+180)*12-.5,indexing='ij')
sm=lambda A:nd.map_coordinates(A,[yy,xx],order=1,mode='nearest').astype(np.float32)
Ec=sm(rd('wc/elev/wc2.1_5m_elev.tif'))
T=np.stack([sm(rd(f'wc/tavg/wc2.1_5m_tavg_{m:02d}.tif'))-.0065*(zs-Ec) for m in range(1,13)])
P=np.stack([sm(rd(f'wc/prec/wc2.1_5m_prec_{m:02d}.tif')) for m in range(1,13)])
days=np.array([31,28.25,31,30,31,30,31,31,30,31,30,31])
def snow(dT):
  t=T+dT;fs=np.clip((3-t)/4,0,1);S=np.zeros((R,K),np.float32);liq=[];melt=[]
  for yr in range(3):
    for m in range(12):
      S+=P[m]*fs[m];M=np.minimum(S,np.maximum(t[m]+1,0)*4*days[m]);S-=M
      if yr==2: liq.append(P[m]*(1-fs[m])+M);melt.append(M)
    if yr<2:S=np.minimum(S,2000)
  return np.array(liq),np.array(melt),(P*fs).sum(0)/np.maximum(P.sum(0),1)
L0,M0,F0=snow(0);L2,M2,F2=snow(2)
b=xr.open_dataset('be/be.nc');b=b.isel(time=slice(1560,None));t=b.time.values;an=b.temperature.values
Y=np.arange(1980,2025);A=np.stack([an[(t>=y)&(t<y+1)].mean(0) for y in Y]);x=Y-Y.mean()
tr=np.tensordot(x,np.nan_to_num(A-A.mean(0)),1)/(x**2).sum()*10; tr[np.isnan(A).any(0)]=np.nan
i=nd.distance_transform_edt(np.isnan(tr),return_distances=False,return_indices=True);tr=tr[tuple(i)][::-1]
W=nd.map_coordinates(tr,np.meshgrid(90-lat-.5,lon+179.5,indexing='ij'),order=1,mode='nearest').astype(np.float32)
with rasterio.open('gem/pga/v2023_1_pga_475_rock_3min.tif') as r:
  g=r.read(1).astype(np.float32);nv=r.nodata;g[(g==nv)|(g<0)|~np.isfinite(g)]=0;tf=r.transform
rr=((lat-tf.f)/tf.e-.5);co=((lon-tf.c)/tf.a-.5)
pga=nd.map_coordinates(g,np.meshgrid(rr,co,indexing='ij'),order=1,mode='constant').astype(np.float32)
h=pd.read_hdf('oggm/hug.hdf');h=h[h.period=='2010-01-01_2020-01-01'].reset_index().set_index('rgiid');rg=pd.read_hdf('oggm/rgi.h5')
rg=rg.reset_index();rg=rg.set_index('RGIId' if 'RGIId' in rg else rg.columns[0]).join(h[['dmdtda']]);
ii=np.clip(((90-rg.CenLat)*10).astype(int),0,R-1).values;jj=np.clip(((rg.CenLon+180)*10).astype(int),0,K-1).values;ix=ii*K+jj
b_=lambda w:np.bincount(ix,w,R*K).reshape(R,K).astype(np.float32)
Am=np.minimum(rg.Area.values,120)
ga=b_(Am);gm=b_(np.nan_to_num(rg.dmdtda.values)*Am);gn=b_(np.ones(len(rg)))
# area near cell
gA=nd.gaussian_filter(ga,[.8,.8])
s=2.5;gmb=nd.gaussian_filter(gm,[s,s])/np.maximum(nd.gaussian_filter(ga,[s,s]),1e-6);gmb[nd.gaussian_filter(ga,[s,s])<1e-3]=0
# NASA susceptibility mean and share high
with rasterio.open('lss/lss.tif') as r:
  l=np.zeros((R,K),np.float32)
  for n in range(r.height//12):
    a=r.read(1,window=((n*12,n*12+12),(0,43200)));v=np.where((a>0)&(a<=5),a,0).astype(np.float32);l[180+n]=np.sqrt((v.reshape(12,3600,12)**2).mean((0,2)))
np.savez_compressed('out/clim.npz',zs=zs.astype('f4'),maat=T.mean(0),Pann=P.sum(0),liqpk=L0.max(0),liqmon=L0.argmax(0),liqpk2=L2.max(0),melt=M0.sum(0),F0=F0,F2=F2,warm=W,pga=pga,ga=ga,gA=gA,gmb=gmb,gn=gn,lss=l)
for nme,la,lo in[('Langtang',28.27,85.52),('Blatten',46.4,7.85),('Chamoli',30.38,79.73),('Huascaran',-9.12,-77.6),('Kolka',42.73,44.45),('Greenland',72,-50)]:
  i=int((90-la)*10);j=int((180+lo)*10);print(nme,[(k,round(float(v[i,j]),2)) for k,v in dict(zs=zs,maat=T.mean(0),P=P.sum(0),liq=L0.max(0),liq2=L2.max(0),mon=L0.argmax(0)+1,melt=M0.sum(0),F0=F0,F2=F2,warm=W,pga=pga,ga=ga,gA=gA,gmb=gmb,lss=l).items()])
