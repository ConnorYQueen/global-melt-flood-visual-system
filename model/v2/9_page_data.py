"""Collects the numbers shown on the site into data.js and mdata.js."""
import json,numpy as np,pickle
o='out/';S='../site_out/';J=json.load(open(o+'ml_meta.json'));M=J['res'];R=json.load(open(o+'rr.json'));A=json.load(open(o+'audit.json'))
V=[['Glacier terrain, all regions','glacier'],['Within mountain ranges','within_range'],['Rock and rock-ice failures, within ranges','rock_within'],['All modeled terrain','world']]
val=[[t]+[round(M[m][k],3) for m in('full','no_climate','relief')] for t,k in V]
P=[[round(float(a),2),round(float(b),1)] for a,b in json.load(open(o+'prof2.json'))]
open(S+'data.js','w').write('const RANGES='+json.dumps(R,ensure_ascii=False)+';\nconst VAL='+json.dumps(val)+';\nconst PROF='+json.dumps(P)+';\n')
lam=np.load(o+'lam.npy');q=np.percentile(lam,[5,50,95],axis=1);f=q[2]/q[0];top=q[1]>np.quantile(q[1],.95);g=np.percentile(lam.sum(0),[5,50,95])
# exponent on weakening ground implied by the fitted thaw coefficient, at +2 C, for the location cells
I=np.load(o+'ml_in.npz');X=np.load(o+'phys.npy',mmap_mode='r')[I['di'],I['dj']];s0=X[:,5]/X[:,0];s2=X[:,7]/X[:,0];i=J['cols'].index('bond_loss');b=[c for c in A['coef'] if c[0]=='bond_loss'][0]
L=json.load(open(S+'loc.json'));L0=json.load(open(o+'loc.json'));k=np.array([l['k'] for l in L0]);k=k[s0[k]>.002];lr=np.log(s2[k]+.01)-np.log(s0[k]+.01);d=(np.sqrt(s2[k])-np.sqrt(s0[k]))/J['sd'][i];ge=[float(np.median(c*d/lr)) for c in b[1:]]
A['glob']=dict(rate=g.tolist(),cell_factor=float(np.median(f)),cell_factor_top=float(np.median(f[top])),implied_exp=ge,corrected=True)
A['ranges']=[[r['name'],r['obs'],*r['rate']] for r in R]
open(S+'mdata.js','w').write('const AU='+json.dumps(A,ensure_ascii=False)+';\n');print(A['glob'],val,[ (r['name'],r['share5']) for r in R[:7]])
