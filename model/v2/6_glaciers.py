"""Glacier area and volume 2000-2100 for the glaciers around each location. OGGM standard projections (Zekollari/Schuster et al.), 5 climate models x 3 pathways."""
import json,numpy as np,h5py,subprocess,os,re,sys
from concurrent.futures import ThreadPoolExecutor
P='https://cluster.klima.uni-bremen.de/~oggm/oggm-standard-projections/oggm_v16/2023.3/CMIP6/2100';G=['MPI-ESM1-2-HR','GFDL-ESM4','MRI-ESM2-0','EC-Earth3','CESM2'];S=['ssp126','ssp245','ssp585']
L=json.load(open('out/loc.json'));ids=sorted({g for l in L for g in l['gl']});by={}
for g in ids: by.setdefault((g[6:8],(int(g[9:])-1)//1000*1000),[]).append(g)
idx={}
for r in {k[0] for k in by}:
  t=subprocess.run(['curl','-s',f'{P}/RGI{r}/'],capture_output=True,text=True).stdout;idx[r]=sorted(set(re.findall(r'href="(run_hydro[^"]+\.nc)"',t)))
def job(a):
  (r,b),g,s=a;f=[x for x in idx[r] if f'_{g}_{s}_' in x and f'Batch_{b}_' in x]
  if not f: return None
  t=f'/tmp/og_{r}_{b}_{g}_{s}.nc';subprocess.run(['curl','-s','--retry','3','-o',t,f'{P}/RGI{r}/{f[0]}'])
  try:
    with h5py.File(t) as h:
      q=[x.decode() if isinstance(x,bytes) else str(x) for x in h['rgi_id'][:]];ix={x:i for i,x in enumerate(q)};w=[(x,ix[x]) for x in by[(r,b)] if x in ix];o={x:(h['area'][:,i].astype(np.float32),h['volume'][:,i].astype(np.float32)) for x,i in w}
  except Exception as e: print(t,e,flush=True);o=None
  if os.path.exists(t): os.remove(t)
  return (g,s,o)
J=[(k,g,s) for k in by for g in G for s in S];print(len(J),flush=True);D={}
with ThreadPoolExecutor(8) as ex:
  for n,x in enumerate(ex.map(job,J)):
    if x and x[2]:
      for k,v in x[2].items(): D[(k,x[0],x[1])]=v
    if n%60==0: print(n,flush=True)
np.save('out/og.npy',D,allow_pickle=True);print('done',len(D))
