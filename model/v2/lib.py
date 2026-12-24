import numpy as np,cv2,os,math,urllib.request
from numba import njit
import heapq
N=1024
def tile(x,y):
  f=f'dem10/{x%N}_{y}.png'
  if not os.path.exists(f): open(f,'wb').write(urllib.request.urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/10/{x%N}/{y}.png').read())
  a=cv2.imread(f).astype(np.int32);return (a[...,2]*256+a[...,1]+a[...,0]/256.-32768).astype(np.float32)
def px(la,lo): return (lo+180)/360*N*256,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*N*256
def ll(x,y): return np.degrees(np.arctan(np.sinh(np.pi*(1-2*np.asarray(y)/(N*256))))),np.asarray(x)/(N*256)*360-180
def patch(la,lo,half):  # half width in pixels; returns z, x0, y0 (global pixel of corner), metres per pixel
  X,Y=px(la,lo);x0,y0=int(X)-half,int(Y)-half;n=2*half+1;z=np.zeros((n,n),np.float32)
  for ty in range(y0//256,(y0+n-1)//256+1):
    for tx in range(x0//256,(x0+n-1)//256+1):
      t=tile(tx,ty);a0,a1=max(y0,ty*256),min(y0+n,ty*256+256);b0,b1=max(x0,tx*256),min(x0+n,tx*256+256);z[a0-y0:a1-y0,b0-x0:b1-x0]=t[a0-ty*256:a1-ty*256,b0-tx*256:b1-tx*256]
  return z,x0,y0,40075017*math.cos(math.radians(la))/(N*256)
@njit(cache=True)
def flood(z):
  H,W=z.shape;f=z.copy();par=-np.ones((H,W),np.int64);seen=np.zeros((H,W),np.bool_);h=[(z[0,0],0)]
  seen[0,0]=True
  for i in range(H):
    for j in range(W):
      if (i==0 or j==0 or i==H-1 or j==W-1) and not seen[i,j]: heapq.heappush(h,(z[i,j],i*W+j));seen[i,j]=True
  while h:
    v,k=heapq.heappop(h);i,j=k//W,k%W
    for a in range(-1,2):
      for b in range(-1,2):
        p,q=i+a,j+b
        if 0<=p<H and 0<=q<W and not seen[p,q]:
          seen[p,q]=True;par[p,q]=k;f[p,q]=max(z[p,q],v+1e-3);heapq.heappush(h,(f[p,q],p*W+q))
  return f,par
def route(z,par,i,j):
  W=z.shape[1];o=[(i,j)];k=par[i,j]
  while k>=0: o.append((k//W,k%W));k=par[k//W,k%W]
  return np.array(o)
@njit(cache=True)
def block(s,z,mu,xi,h):  # Voellmy lumped mass (Voellmy 1955; Koerner 1976). s horizontal m. returns stop index, time at each node
  g=9.81;E=0.;n=len(s);t=np.zeros(n);T=0.;v=0.
  for k in range(1,n):
    ds=s[k]-s[k-1];dz=z[k-1]-z[k]
    if ds<=0: t[k]=T;continue
    th=math.atan2(dz,ds);L=math.hypot(ds,dz);m=8
    for q in range(m):
      dl=L/m;E+=dl*(g*(math.sin(th)-mu*math.cos(th))-g*2*E/(xi*h))
      if E<=0 and k>3: return k-1,t
      E=max(E,.5);v=math.sqrt(2*E);T+=dl/v
    t[k]=T
  return n-1,t
def hflow(Vm): return .1*(Vm*1e6)**(1/3)
def smooth(z,n=5):
  z=np.minimum.accumulate(z);k=np.ones(n)/n;p=np.pad(z,n//2,mode='edge');return np.minimum.accumulate(np.convolve(p,k,'valid'))
