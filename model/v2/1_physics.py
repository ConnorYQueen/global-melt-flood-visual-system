"""Physics layer on ~130 m terrain, aggregated to 0.1 deg cells.
Rock temperature: MARST = 1.677 + 1.096*MAAT + 0.019*PISR (Boeckli et al. 2012, doi 10.5194/tc-6-125-2012).
Ice-joint strength: tau = sig*(0.42-0.21T) + (53.3-73.5T) kPa, T in [-8,-0.5] C, sig 100-400 kPa (Mamot et al. 2018, doi 10.5194/tc-12-3333-2018).
Planar slab, limit equilibrium, pseudo-static shaking kh = 0.5*PGA (475 yr)."""
import numpy as np,cv2,os,sys,math,time,glob
from numba import njit
from multiprocessing import Pool
from scipy import ndimage as nd
K=3600;R=1800
GX=np.array([-2.85697,-1.355626,0.,1.355626,2.85697]);GW=np.array([.0112574,.2220759,.5333333,.2220759,.0112574])
def pisr():
  la=np.arange(-60,85);sl=np.arange(0,91,5);az=np.arange(0,360,15);T=np.zeros((len(la),len(sl),len(az)),np.float32)
  S0=1361.;D=np.arange(8,366,15.2);h=np.radians(np.arange(-180,180,10)+5)
  s=np.radians(sl)[:,None,None];a=np.radians(az)[None,:,None]
  for i,l in enumerate(np.radians(la)):
    q=0
    for d in D:
      dec=math.radians(23.44)*math.sin(2*math.pi*(284+d)/365);e0=1+.033*math.cos(2*math.pi*d/365)
      sz=np.sin(l)*np.sin(dec)+np.cos(l)*np.cos(dec)*np.cos(h);x=-np.cos(dec)*np.sin(h);y=np.cos(l)*np.sin(dec)-np.sin(l)*np.cos(dec)*np.cos(h) # east, north
      c=np.cos(s)*sz+np.sin(s)*(np.sin(a)*x+np.cos(a)*y);q=q+S0*e0*(np.maximum(c,0)*(sz>0)).mean(-1)
    T[i]=q/len(D)
  return T
@njit(cache=True)
def phi(x): return .5*math.erfc(-x/1.4142135623730951)
@njit(cache=True)
def run(z,lat,lon,t0,dem0,pga,warm,PT,DT,out,px0,D):
  H,W=z.shape;g=26.5
  for i in range(1,H-1):
    la=lat[i];px=px0*math.cos(math.radians(la));ri=int((90-la)*10)
    if ri<0 or ri>=1800: continue
    il=min(max(int(round(la))+60,0),144)
    for j in range(1,W-1):
      cj=int((lon[j]+180)*10)%3600;o=ri*3600+cj;zz=z[i,j]
      if zz<=0: continue
      gx=(z[i,j+1]-z[i,j-1])/(2*px);gy=(z[i-1,j]-z[i+1,j])/(2*px)   # east, north
      sl=math.atan(math.hypot(gx,gy));sd=math.degrees(sl);out[o,0]+=1
      if sd<30: continue
      asp=math.degrees(math.atan2(-gx,-gy))%360   # downslope azimuth
      q=PT[il,min(18,int(round(sd/5))),int(round(asp/15))%24]
      ma=t0[i>>4,j>>4]-.0065*(zz-dem0[i>>4,j>>4])
      T0=1.677+1.096*ma+.019*q
      out[o,1]+=1;out[o,2]+=sd>=40;out[o,3]+=T0;out[o,4]+=q
      k=.5*pga[ri,cj];c=math.cos(sl);s=math.sin(sl);sg=g*D*c*c;ta=g*D*s*c
      sg2=max(sg-k*g*D*s*c,20.);ta2=ta+k*g*D*c*c
      # the 1.62 C residual error of the rock-temperature equation is averaged over with 5 Gauss-Hermite nodes
      for u in range(5):
        Tu=T0+1.62*GX[u]
        if Tu>-.5: continue           # not ice-bonded in the baseline climate
        for m in range(DT.shape[0]):
          T=Tu+warm[ri,cj]+DT[m]
          if T<-12: continue
          if T>-.5: p=1.;p2=1.          # ice bond lost
          else:
            Tc=max(T,-8.);S=sg*(.42-.21*Tc)+53.3-73.5*Tc;sd_=math.sqrt((sg*.15)**2+(sg*.06*Tc)**2+20.6**2+(8.8*Tc)**2)
            p=phi((ta-S)/sd_);S2=sg2*(.42-.21*Tc)+53.3-73.5*Tc;p2=phi((ta2-S2)/sd_)
          out[o,5+m]+=p*GW[u]
          if m==0: out[o,5+DT.shape[0]]+=p2*GW[u]
DT=np.array([0.,1,2,3,4,5])
def init():
  global t0f,e0f,pg,wm,PT
  c=np.load('out/clim.npz');pg=c['pga'].astype(np.float32);b=np.load('out/base5m.npz');t0f=b['T'];e0f=b['E'];PT=np.load('out/pisr.npy')
  # warming since the 1970-2000 climate, reaching 15 m depth (linear-ramp conduction solution, Carslaw & Jaeger 1959)
  kap=1.3e-6*3.156e7;t=40.;zd=15.;x=zd/(2*math.sqrt(kap*t));att=((t+zd*zd/(2*kap))*math.erfc(x)-zd*math.sqrt(t/(math.pi*kap))*math.exp(-x*x))/t
  wm=(c['warm']*4*att).astype(np.float32)
def work(fs):
  out=np.zeros((R*K,12),np.float32);n=1024*256
  for f in fs:
    a=cv2.imread(f)
    if a is None: continue
    x,y=map(int,os.path.basename(f)[:-4].split('_'));a=a.astype(np.int32);z=(a[...,2]*256+a[...,1]+a[...,0]/256.-32768).astype(np.float32)
    z=np.pad(z,1,mode='edge')
    la=np.degrees(np.arctan(np.sinh(np.pi*(1-2*(y*256+np.arange(-1,257)+.5)/n))));lo=(x*256+np.arange(-1,257)+.5)/n*360-180
    gi=np.clip(la[8:258:16][:16],-89,89);gj=lo[8:258:16][:16]
    yy,xx=np.meshgrid((90-gi)*12-.5,(gj+180)*12-.5,indexing='ij')
    tt=nd.map_coordinates(t0f,[yy,xx],order=1,mode='nearest');ee=nd.map_coordinates(e0f,[yy,xx],order=1,mode='nearest')
    tt=np.pad(tt,((0,1),(0,1)),mode='edge').astype(np.float32);ee=np.pad(ee,((0,1),(0,1)),mode='edge').astype(np.float32)
    run(z,la,lo,tt,ee,pg,wm,PT,DT,out,40075017./n,15.)
  return out
if __name__=='__main__':
  t=time.time();import rasterio
  def rd(p):
    with rasterio.open(p) as r: a=r.read(1).astype(np.float32);a[a<-1e4]=np.nan
    i=nd.distance_transform_edt(np.isnan(a),return_distances=False,return_indices=True);return a[tuple(i)]
  np.savez('out/base5m.npz',T=rd('wc/bio/wc2.1_5m_bio_1.tif'),E=rd('wc/elev/wc2.1_5m_elev.tif'));P=pisr();np.save('out/pisr.npy',P);i=46+60;print('PISR 46N flat',P[i,0,0],'60deg N',P[i,12,0],'S',P[i,12,12])
  fs=sorted(glob.glob('dem10/*.png'));print(len(fs));init();tot=np.zeros((R*K,12),np.float32)
  with Pool(2,initializer=init) as p:
    for o in p.imap_unordered(work,[fs[k::12] for k in range(12)]): tot+=o;print(round(time.time()-t),flush=True)
  np.save('out/phys.npy',tot.reshape(R,K,12))
