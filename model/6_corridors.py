# corridors downstream of top-10% risk cells + Langtang profile
import numpy as np,pyogrio,shapely,glob,json,cv2,urllib.request,math
m=np.load('out/model.npz');RK=m['RK'];R,K=RK.shape;TH=.4445
out=[];
for reg in 'as si eu na ar sa au af'.split():
  f=pyogrio.read_dataframe(glob.glob(f'riv/{reg}/*.shp')[0],columns=['HYRIV_ID','NEXT_DOWN','LENGTH_KM','DIST_DN_KM','UPLAND_SKM']);g=f.geometry.values;b=shapely.bounds(g);mx=(b[:,0]+b[:,2])/2;my=(b[:,1]+b[:,3])/2
  h=RK[np.clip(((90-my)*10).astype(int),0,R-1),np.clip(((mx+180)*10).astype(int),0,K-1)]
  ids=f.HYRIV_ID.values;o=np.argsort(ids);nx=f.NEXT_DOWN.values;q=np.minimum(np.searchsorted(ids[o],nx),len(o)-1);nxt=np.where((nx>0)&(ids[o][q]==nx),o[q],-1);L=f.LENGTH_KM.values;U=f.UPLAND_SKM.values
  best={};
  for a in np.where((h>=TH)&(U>=100))[0]:
    k,dd=a,0.
    while k>=0 and dd<100:
      if best.get(k,0)>=h[a] and dd>0 and k in best and best[k]>=h[a]: 
        pass
      best[k]=max(best.get(k,0),h[a]);dd+=L[k];k=nxt[k]
  sel=[k for k in best if U[k]>=250]
  for k in sel: out.append([int(best[k]*100)]+(shapely.get_coordinates(shapely.simplify(g[k],.015))*100).round().astype(int).ravel().tolist())
  print(reg,len(best),len(sel))
  if reg=='as':
    # start: reach nearest Lhende confluence; choose nearest reach to source w/ upland>=50
    pt=shapely.Point(85.50,28.345);dist=shapely.distance(g,pt);k=int(np.argmin(np.where(U>=30,dist,9)));path=[];tot=0
    while k>=0 and tot<260: path.append(shapely.get_coordinates(g[k]));tot+=L[k];k=nxt[k]
    np.save('out/path.npy',np.concatenate(path));print('start',path[0][0],dist.min())
json.dump(out,open('../../assets/rivers.json','w'),separators=(',',':'));print(len(out))
xy=np.load('out/path.npy');xy=np.r_[[[85.50,28.30]],xy]
Zm=10;cache={}
def el(la,lo):
  n=2**Zm*256;x=(lo+180)/360*n;y=(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n;t=(int(x//256),int(y//256))
  if t not in cache:
    a=cv2.imdecode(np.frombuffer(urllib.request.urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Zm}/{t[0]}/{t[1]}.png').read(),np.uint8),1).astype(float);cache[t]=a[...,2]*256+a[...,1]+a[...,0]/256-32768
  a=cache[t];i,j=int(y%256),int(x%256);return a[max(0,i-2):i+3,max(0,j-2):j+3]
P=[];D=0;last=None
for la,lo in xy[:,::-1]:
  if last: 
    dl=math.hypot((la-last[0])*111.2,(lo-last[1])*111.2*math.cos(math.radians(la)));D+=dl
  e=el(la,lo);P.append((D,float(np.median(e) if D==0 else e.min()),la,lo));last=(la,lo)
P=np.array(P);z=P[:,1].copy();z[1:]=np.minimum.accumulate(z[1:])
for nme,la,lo in[('Rasuwagadhi',28.278,85.378),('Betrawati',27.975,85.18),('Trishuli',27.92,85.14),('Devghat',27.73,84.43)]:
  q=np.argmin(np.hypot(P[:,2]-la,P[:,3]-lo));print(nme,P[q],z[q])
print(P[:6]);s=np.linspace(0,len(P)-1,min(260,len(P))).astype(int);json.dump([[round(P[i,0],1),round(z[i])] for i in s],open('out/prof.json','w'));print(len(P),P[-1])
