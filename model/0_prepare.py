"""Elevation tiles, compact population grid and Greenland mask. Run inside model/work."""
import math,subprocess,numpy as np,rasterio,geopandas as gp,rasterio.features as rf
from pathlib import Path
from rasterio.transform import from_bounds
f=lambda la:int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*128)
with open('dem.cfg','w') as o:
  for y in range(f(84),f(-60)+1):
    for x in range(128):
      if not Path(f'dem/{x}_{y}.png').exists(): o.write(f'url="https://s3.amazonaws.com/elevation-tiles-prod/terrarium/7/{x}/{y}.png"\noutput="dem/{x}_{y}.png"\n')
if Path('dem.cfg').stat().st_size: subprocess.run(['curl','-sf','--parallel','--parallel-max','40','--retry','3','-K','dem.cfg'],check=True)
r=rasterio.open('pop/wp.tif');o=np.lib.format.open_memmap('out/pop.npy','w+',np.uint16,r.shape)
for y in range(0,r.shape[0],720):
  a=r.read(1,window=((y,min(y+720,r.shape[0])),(0,r.shape[1])));a[~(a>0)]=0;o[y:y+a.shape[0]]=np.minimum(np.rint(a),65535)
g=gp.read_file('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson')
np.save('out/gl.npy',rf.rasterize(g[g.ADMIN=='Greenland'].geometry.buffer(.15),(1800,3600),transform=from_bounds(-180,-90,180,90,3600,1800)).astype(bool))
