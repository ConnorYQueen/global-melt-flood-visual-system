import numpy as np,cv2,json
m=dict(np.load('out/model.npz'));c=dict(np.load('out/clim.npz'));d=dict(np.load('out/terr.npz'));ro=np.load('out/rob.npz');dom=m['dom']
def q(a,lo,hi,mask=dom): return np.where(mask,1+np.clip((a-lo)/(hi-lo),0,1)*254,0).round().astype(np.uint8)
S=lambda n,a,b,e: cv2.imwrite(f'../../assets/{n}.png',np.dstack([e,b,a]))
S('la',q(m['RK'],0,1),q(m['H'],0,1),q(np.log10(m['E']+1),0,6))
S('lb',q(c['maat'],-20,10),q(c['gmb'],-2,.5,dom&(c['gA']>1e-3)),q(c['warm'],0,1))
S('lc',q(c['liqpk'],0,800),q(c['pga'],0,1),q(c['F0']-c['F2'],0,.4))
S('ld',q(c['lss'],0,5,c['lss']>.5),q(ro['fr'],0,1),q(d['rel'],0,5000))
Z=np.load('out/Z.npy',mmap_mode='r');la=np.load('out/lat.npy');H,W=2048,4096
s=Z[::4,::4].astype(np.float32);sl=la[::4]
lt=90-(np.arange(H)+.5)*180/H;row=np.interp(-lt,-sl,np.arange(len(sl))).astype(np.float32)
s2=cv2.boxFilter(np.concatenate([s,s[:,:8]],1),-1,(2,2))[:,:W*2]
z=cv2.remap(s2,np.repeat((np.arange(W,dtype=np.float32)*2+.5)[None],H,0),np.repeat(row[:,None],W,1),cv2.INTER_LINEAR)
z[lt>84]=-3000
z[lt<-60]=np.where(True,np.nan,0)
ant=lt<-60
z=np.nan_to_num(z,nan=-3500)
px=40075000/W*np.maximum(np.cos(np.radians(lt)),.1)[:,None]
gy,gx=np.gradient(z);gx=gx/px*9;gy=gy/(20037500/H)*9
sh=np.clip((1+(-gx*.7*-1*-1+gy*-.7)*.55)/np.sqrt(1+gx**2+gy**2)**.9,.25,1.35)
import geopandas as gp,rasterio.features as rf
from rasterio.transform import from_bounds
N='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/'
TT=from_bounds(-180,-90,180,90,W,H)
cg=gp.read_file(N+'ne_50m_admin_0_countries.geojson');GL=rf.rasterize(cg[cg.ADMIN=='Greenland'].geometry,(H,W),transform=TT)>0
NL=rf.rasterize(gp.read_file(N+'ne_50m_land.geojson').geometry,(H,W),transform=TT)>0
LK=rf.rasterize(gp.read_file(N+'ne_50m_lakes.geojson').geometry,(H,W),transform=TT)>0
land=((z>0)|(NL&(z>-450)))&~LK
t=np.clip(z/5500,0,1)[...,None];L=(1-t)*np.array([205,209,204])+t*np.array([246,246,243])
o=np.clip(-z/6000,0,1)[...,None];o=np.where(LK[...,None],0,o);O=(1-o)*np.array([128,164,180])+o*np.array([62,96,117])
img=np.where(GL[...,None],[236,238,237],np.where(land[...,None],L*np.clip(sh,.4,1.12)[...,None],O*np.clip(sh**.35,.8,1.1)[...,None]))
# natural earth coast for Antarctica
g=gp.read_file('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson');M=rf.rasterize(g.geometry,(H,W),transform=from_bounds(-180,-90,180,90,W,H))
img=np.where((ant[:,None]&(M>0))[...,None],[232,234,232],img)
b=gp.read_file('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_boundary_lines_land.geojson');out=[]
for ge in b.geometry.simplify(.05).explode(): out.append((np.array(ge.coords)*100).round().astype(int).ravel().tolist())
json.dump(out,open('../../assets/borders.json','w'),separators=(',',':'))
cv2.imwrite('../../assets/base.jpg',np.clip(img,0,255).astype(np.uint8)[...,::-1],[1,88])
RK=m['RK'];lat=90-(np.arange(1800)+.5)/10;wa=np.repeat(np.cos(np.radians(lat))[:,None],3600,1)*123.6
print('>=Langtang',(RK>=RK[617,2655]).sum(),RK[617,2655],(wa*(RK>=RK[617,2655])).sum(),'top5 cells',(RK>=.522).sum(),(wa*(RK>=.522)).sum(),'domain km2',wa[dom].sum())
i,j=617,2655;print({k:float(v[i,j]) for k,v in {**m,**c}.items()})

import rasterio,os,zipfile,pandas as pd
os.makedirs('../../downloads',exist_ok=True)
gA=c['gA'];nm={'risk_index':m['RK'],'hazard_index':m['H'],'downstream_people_decay50km':m['E'],'source_zone_MAAT_degC':c['maat'],'source_zone_elev_m':c['zs'],'glacier_mass_balance_2010_2020_mwe_yr':np.where(gA>1e-3,c['gmb'],np.nan),'air_temp_trend_1980_2024_degC_decade':c['warm'],'peak_month_melt_plus_rain_mm':c['liqpk'],'peak_month_melt_plus_rain_plus2C_mm':c['liqpk2'],'snowfall_fraction':c['F0'],'snowfall_fraction_plus2C':c['F2'],'PGA_475yr_g':c['pga'],'local_relief_5km_radius_m':d['rel'].astype('f4'),'top10pct_robustness':ro['fr']}
with rasterio.open('../../downloads/hazard_layers_0p1deg.tif','w',driver='GTiff',height=1800,width=3600,count=len(nm),dtype='float32',crs='EPSG:4326',transform=from_bounds(-180,-90,180,90,3600,1800),nodata=np.nan,compress='deflate') as r:
  for k,(n_,a) in enumerate(nm.items(),1): r.write(np.where(dom,a,np.nan).astype('f4'),k);r.set_band_description(k,n_)
i,j=np.where(dom&(RK>=.523));T=pd.DataFrame({'lat':(90-(i+.5)/10).round(2),'lon':((j+.5)/10-180).round(2),**{k:np.asarray(v)[i,j].round(3) for k,v in nm.items()}}).sort_values('risk_index',ascending=False);T.to_csv('../../downloads/top5pct_cells.csv',index=False);print(len(T));print(T.head(5).T)
