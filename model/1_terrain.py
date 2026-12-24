import numpy as np,cv2,rasterio,math,time,os
from scipy import ndimage as nd
t=time.time()
def yt(la): return int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*128)
y0,y1=yt(84),yt(-60)
H=(y1-y0+1)*256;W=128*256
Z=np.zeros((H,W),np.int16)
for y in range(y0,y1+1):
  for x in range(128):
    a=cv2.imread(f'dem/{x}_{y}.png').astype(np.int32)
    Z[(y-y0)*256:(y-y0)*256+256,x*256:x*256+256]=a[...,2]*256+a[...,1]-32768
print('dem',Z.min(),Z.max(),time.time()-t)
np.save('out/Z.npy',Z)
n=math.pi*(1-2*(np.arange(H)+.5+y0*256)/(128*256)); lat=np.degrees(np.arctan(np.sinh(n))); lon=(np.arange(W)+.5)/W*360-180
np.save('out/lat.npy',lat)
def rd(p):
  with rasterio.open(p) as r: a=r.read(1).astype(np.float32); a[a<-1e4]=np.nan
  # fill nan with nearest
  i=nd.distance_transform_edt(np.isnan(a),return_distances=False,return_indices=True); return a[tuple(i)]
T=rd('wc/bio/wc2.1_5m_bio_1.tif');E=rd('wc/elev/wc2.1_5m_elev.tif')
K=3600;Rw=1800
acc={k:np.zeros((Rw,K),np.float32) for k in ['n','pf','pfs','steep','ze','zw','zsum','cold']}
rel=np.zeros((Rw,K),np.int16);zmax=np.full((Rw,K),-12000,np.int16);smax=np.zeros((Rw,K),np.float32)
rc=((90-lat)*10).astype(int);cc=np.minimum(((lon+180)*10).astype(int),K-1)
B=256
for b in range(0,H,B):
  la=lat[b+B//2];px=40075.017/(W)*math.cos(math.radians(la)); r=max(1,int(round(5/px)));pad=r+2
  a0,a1=max(0,b-pad),min(H,b+B+pad)
  z=np.maximum(np.concatenate([Z[a0:a1,-pad:],Z[a0:a1],Z[a0:a1,:pad]],1),0)
  k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
  R=(cv2.dilate(z,k).astype(np.int32)-cv2.erode(z,k))
  zf=z.astype(np.float32);gy,gx=np.gradient(zf,px*1000);S=np.degrees(np.arctan(np.hypot(gx,gy)))
  s=slice(b-a0,b-a0+B);R=R[s,pad:-pad];S=S[s,pad:-pad];zz=zf[s,pad:-pad]
  yy=np.repeat(((90-lat[b:b+B])*12-.5)[:,None],W,1).astype(np.float32);xx=np.repeat(((lon+180)*12-.5)[None],B,0).astype(np.float32)
  rm=lambda A:np.concatenate([cv2.remap(A,xx[:,q:q+16384],yy[:,q:q+16384],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for q in(0,16384)],1)
  mt=rm(T);me=rm(E)
  M=mt-.0065*(zz-me)
  land=Z[b:b+B]>0
  # permafrost sensitivity window: 0 at +1, 1 from -1 to -4, 0 at -10
  P=np.interp(M,[-10,-4,-1,1],[0,1,1,0]).astype(np.float32)*land
  st=((S>=15)&(R>=800)&land)
  idx=(rc[b:b+B][:,None]*K+cc[None]).ravel()
  def add(k,v): acc[k]+=np.bincount(idx,v.ravel(),Rw*K).reshape(Rw,K)
  add('n',np.ones_like(M));add('steep',st);add('pf',P);add('pfs',P*st);add('cold',(M<0)*st);w=(P+.02)*st;add('zw',w);add('ze',w*zz);add('zsum',np.maximum(zz,0))
  for arr,v in((rel,R),(zmax,Z[b:b+B]),(smax,S)): np.maximum.at(arr.ravel(),idx,v.ravel().astype(arr.dtype))
np.savez_compressed('out/terr.npz',rel=rel,zmax=zmax,smax=smax,**acc)
print(time.time()-t)
i=int((90-28.27)*10);j=int((180+85.52)*10)
for k in ['n','pf','pfs','steep','cold']: print(k,acc[k][i-1:i+2,j-1:j+2])
print(rel[i-1:i+2,j-1:j+2],zmax[i-1:i+2,j-1:j+2],smax[i,j],(acc['ze']/acc['zw'])[i,j])
