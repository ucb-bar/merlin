"""huge.py FOUND.jsonl OUT.jsonl: the declared f32 -> int8 -> f32 division by divisors of every magnitude."""
import json,re,struct,sys
from fractions import Fraction as F
import numpy as np
r=next(r for r in map(json.loads,open(sys.argv[1])) if r['op']=='div.Scalar/f32'); x=struct.unpack('<64f',bytes.fromhex(r['inputs'][0])); t=r['program']; m=re.search(r'value = ([-0-9.e+]+) : f32',t)
q=lambda f:max(-128,min(127,round(f)))
with open(sys.argv[2],'w') as w:
    for e in [*range(16,72,2),63,80,120,-20,-40]:
        for s in (1,-1.37):
            c=float(np.float32(s*2.0**-e)); g=np.float32([q(F(q(F(v)*64))/F(c))/64 for v in x]).tobytes().hex()
            w.write(json.dumps(dict(r,name=f'div f32 by {c:.4g} (2^-{e})',note=repr(c),program=t.replace(m[1],f'{c:.12e}',1),golden=[g]))+'\n')
