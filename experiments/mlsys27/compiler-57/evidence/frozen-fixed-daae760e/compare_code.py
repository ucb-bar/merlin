import glob,hashlib,json,os,re
V='/scratch/loren/verify-57-20261222/'
A=glob.glob(V+'eval/results/o27c-2*')[0]; B=glob.glob(V+'eval/results/o27d-2*')[0]
def load(R):
    m={}
    for f in glob.glob(R+'/**/kernel.ll',recursive=True): m[f.split('/')[-3]]=f
    return m
h=lambda p:hashlib.sha256(re.sub(rb'(?m)^(;|source_filename).*$',b'',open(p,'rb').read())).hexdigest()
a,b=load(A),load(B); print(len(a),len(b),'names differ',set(a)^set(b))
ch=sorted(n for n in a if n in b and h(a[n])!=h(b[n])); print('public programs with changed code',len(ch)); print(ch)
json.dump(ch,open('/scratch2/loren/aws/m27-fix/fix27c/changed-capsules.json','w'))
H=V+'h193-rt/'; ops=[]
for d in sorted(glob.glob(H+'o27c/runs193/o27c/f_*')):
    n=d.split('_')[-1]; x=d+'/kernel.ll'; y=f'{H}o27d/runs193/o27d/f_{n}/kernel.ll'
    if os.path.exists(x) and os.path.exists(y) and h(x)!=h(y): ops.append(n)
import csv
nm={r['n']:(r['overload'],r['klass']) for r in csv.DictReader(open(V+'h193-src/result-193-o27d.csv'))}; print('official op programs with changed code',[(n,*nm.get(n,('?','?'))) for n in ops])
