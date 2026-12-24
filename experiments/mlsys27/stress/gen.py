#!/usr/bin/env python3
"""gen.py SEED COUNT OUT WORKERS: random programs of the 57 device operations, with PyTorch or exact-integer answers.
Shares no code with the operation suite, its fresh draw or its grader.  The capture frontend (m2m) is the only common part."""
import json,math,random,re,sys
FORMS="/scratch2/loren/store-merlin/freeze27c-full/experiments/mlsys27/operation-suite/form-cases.jsonl"
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,'/scratch/loren/core-aten-snap/run10f/m2m')

def scalar(r):
    """Any finite number: small, decimal, integer, irrational-looking, tiny, huge, next to a power of two."""
    k=r.randrange(8)
    if k==0: v=r.randint(-127,127)
    elif k==1: v=round(r.uniform(-10,10),r.randint(1,3))
    elif k==2: v=r.uniform(-1,1)
    elif k==3: v=r.choice([-1,1])*math.exp(r.uniform(-60,60))
    elif k==4: v=r.randint(-2**31,2**31-1)
    elif k==5: v=r.choice([-1,1])*2.0**r.randint(-40,40)
    elif k==6: v=r.choice([-1,1])*(2.0**r.randint(0,20)+r.choice([-1,1])*r.choice([1,.5,2.0**-8]))
    else: v=r.randint(1,99)/r.randint(2,99)
    return v or 7
def dims(r,rank,top=40,cap=1500):
    while True:
        s=[r.choice([1,2,3,r.randint(1,8),r.choice([15,16,17,31,32,33]),r.randint(1,top)]) for _ in range(rank)]
        if math.prod(s)<=cap: return s
def values(r,shape,dt):
    import torch
    lo,hi=(0,1) if dt=='bool' else (-128,127) if dt=='int8' else (-2**31,2**31-1); n=math.prod(shape); edge=[lo,lo+1,-1,0,1,hi-1,hi] if hi>1 else [0,1]
    v=[r.choice(edge) if r.random()<.15 else r.randint(lo,hi) if r.random()<.6 else r.randint(max(lo,-100),min(hi,100)) for _ in range(n)]
    return torch.tensor(v,dtype=getattr(torch,dt)).reshape(shape)

def torch_case(op,r,dt):
    """(function, inputs) for one integer operation."""
    import torch
    A=torch.ops.aten; T=lambda s: values(r,s,dt); s=dims(r,r.randint(1,4)); ax=r.randrange(len(s))
    small=lambda: r.randint(-128,127) if dt=='int8' else r.randint(-2**31,2**31-1)
    bs=[1 if r.random()<.3 else x for x in s]
    if op in('mul.Scalar','div.Scalar'):
        c=scalar(r); f=getattr(A,op.split('.')[0]).Scalar
        if op=='mul.Scalar' and isinstance(c,int): c=small()
        return (lambda x:f(x,c)),[T(s)],c
    if op in('add.Scalar','sub.Scalar'):
        c=scalar(r); f=getattr(A,op.split('.')[0]).Scalar
        if isinstance(c,int): c=small(); a=r.randint(-9,9)
        else: a=r.choice([1,1,r.randint(-9,9),round(r.uniform(-3,3),2)])
        return (lambda x:f(x,c,a)),[T(s)],(c,a)
    if op in('add.Tensor','sub.Tensor'):
        a=r.choice([1,1,-1,2,r.randint(-20,20)]); f=getattr(A,op.split('.')[0]).Tensor; return (lambda x,y:f(x,y,alpha=a)),[T(s),T(bs)],a
    if op=='neg': return (lambda x:A.neg(x)),[T(s)],''
    if op=='relu': return (lambda x:A.relu(x)),[T(s)],''
    if op=='mm':
        m,k,n=(r.choice([1,3,16,17,r.randint(1,40)]) for _ in 'mkn'); return (lambda x,y:A.mm(x,y)),[T([m,k]),T([k,n])],''
    if op=='bmm':
        b,m,k,n=r.randint(1,4),*(r.choice([1,3,16,17,r.randint(1,24)]) for _ in 'mkn'); return (lambda x,y:A.bmm(x,y)),[T([b,m,k]),T([b,k,n])],''
    if op=='addmm':
        m,k,n=(r.choice([1,3,16,17,r.randint(1,24)]) for _ in 'mkn'); be,al=r.choice([(1,1),(1,1),(r.randint(-5,5),r.randint(-5,5))])
        return (lambda c,x,y:A.addmm(c,x,y,beta=be,alpha=al)),[T(r.choice([[m,n],[n],[1,n],[m,1],[1]])),T([m,k]),T([k,n])],(be,al)
    if op=='convolution':
        g=r.choice([1,1,1,2]); ci,co=g*r.randint(1,5),g*r.randint(1,5); kh,kw=r.randint(1,3),r.randint(1,3); st=[r.randint(1,2),r.randint(1,2)]; pd=[r.randint(0,2),r.randint(0,2)]; dl=[r.randint(1,2),r.randint(1,2)]
        h=max(1,dl[0]*(kh-1)+1-2*pd[0])+r.randint(0,7); w=max(1,dl[1]*(kw-1)+1-2*pd[1])+r.randint(0,7)
        x,k=T([r.randint(1,2),ci,h,w]),T([co,ci//g,kh,kw]); b=[T([co])] if r.random()<.5 else []
        return (lambda x,k,b=None:A.convolution(x,k,b,st,pd,dl,False,[0,0],g)),[x,k,*b],(st,pd,dl,g)
    if op=='sum.dim_IntList':
        d=r.sample(range(len(s)),r.randint(1,len(s))); kd=r.random()<.5; return (lambda x:A.sum.dim_IntList(x,d,kd)),[T(s)],(d,kd)
    if op=='cumsum': return (lambda x:A.cumsum(x,ax)),[T(s)],ax
    if op=='cat':
        o=list(s); o[ax]=r.randint(1,20); return (lambda x,y:A.cat([x,y],ax)),[T(s),T(o)],ax
    if op=='select_scatter': i=r.randrange(s[ax]); o=s[:ax]+s[ax+1:]; return (lambda x,y:A.select_scatter(x,y,ax,i)),[T(s),T(o)],(ax,i)
    if op=='slice_scatter':
        a=r.randrange(s[ax]); b=r.randint(a+1,s[ax]); st=r.randint(1,3); o=list(s); o[ax]=len(range(a,b,st)); return (lambda x,y:A.slice_scatter(x,y,ax,a,b,st)),[T(s),T(o)],(ax,a,b,st)
    if op in('clone','alias','_to_copy'):
        if op=='_to_copy': to=r.choice([torch.int8,torch.int32]); return (lambda x:A._to_copy(x,dtype=to)),[T(s)],str(to)
        f=getattr(A,op); return (lambda x:f(x)),[T(s)],''
    if op=='copy': return (lambda x,y:A.copy(x,y)),[T(s),T(bs)],''
    if op=='constant_pad_nd':
        p=[r.randint(-1 if s[-1-i//2]>3 else 0,4) for i in range(2*r.randint(1,len(s)))]; c=small(); return (lambda x:A.constant_pad_nd(x,p,c)),[T(s)],(p,c)
    if op=='diagonal':
        s=dims(r,r.randint(2,3)); o=r.randint(1-s[0],s[1]-1); return (lambda x:A.diagonal(x,o,0,1)),[T(s)],o
    if op=='expand': return (lambda x:A.expand(x,s)),[T(bs)],s
    if op=='flip': d=r.sample(range(len(s)),r.randint(1,len(s))); return (lambda x:A.flip(x,d)),[T(s)],d
    if op=='permute': d=r.sample(range(len(s)),len(s)); return (lambda x:A.permute(x,d)),[T(s)],d
    if op=='transpose.int': b=r.randrange(len(s)); return (lambda x:A.transpose.int(x,ax,b)),[T(s)],(ax,b)
    if op=='repeat': m=[r.randint(1,3) for _ in s]; return (lambda x:A.repeat(x,m)),[T(s)],m
    if op=='select.int': i=r.randrange(s[ax]); return (lambda x:A.select.int(x,ax,i)),[T(s)],(ax,i)
    if op=='slice.Tensor': a=r.randrange(s[ax]); b=r.randint(a+1,s[ax]); st=r.randint(1,3); return (lambda x:A.slice.Tensor(x,ax,a,b,st)),[T(s)],(ax,a,b,st)
    if op=='split_with_sizes':
        a=r.randint(1,9); b=r.randint(1,9); s[ax]=a+b; return (lambda x:tuple(A.split_with_sizes(x,[a,b],ax))),[T(s)],(a,b,ax)
    if op=='squeeze.dim': s[ax]=1; return (lambda x:A.squeeze.dim(x,ax)),[T(s)],ax
    if op=='squeeze.dims': s[ax]=1; return (lambda x:A.squeeze.dims(x,[ax])),[T(s)],ax
    if op=='unsqueeze': return (lambda x:A.unsqueeze(x,ax)),[T(s)],ax
    if op=='view': n=math.prod(s); d=r.choice([d for d in range(1,n+1) if n%d==0]); return (lambda x:A.view(x,[d,n//d])),[T(s)],d
    if op=='as_strided':
        n=math.prod(s); a,b=r.randint(1,6),r.randint(1,6); p,q=r.randint(0,3),r.randint(0,3); o=r.randint(0,3); need=(a-1)*p+(b-1)*q+o+1
        return (lambda x:A.as_strided(x,[a,b],[p,q],o)),[T([need+r.randint(0,9)])],(a,b,p,q,o)
    if op.startswith(('reflection_pad','replication_pad')):
        n=int(op[-2]); s=[r.randint(1,3),r.randint(1,3)]+[r.randint(3,9) for _ in range(n)]; p=[r.randint(0,2) for _ in range(2*n)]; f=getattr(A,op); return (lambda x:f(x,p)),[T(s)],p
    if op=='full': c=small(); return (lambda x:A.full(s,c,dtype=x.dtype)),[T([1])],(s,c)
    if op=='full_like': c=small(); return (lambda x:A.full_like(x,c)),[T(s)],c
    if op=='fill.Scalar': c=small(); return (lambda x:A.fill.Scalar(x,c)),[T(s)],c
    if op=='scalar_tensor': c=small(); return (lambda x:A.scalar_tensor(c,dtype=x.dtype)),[T([1])],c
    return None

def capture(op,dt,seed):
    import torch,m2m
    r=random.Random(seed); made=torch_case(op,r,dt)
    if made is None: return None
    fn,xs,note=made
    class M(torch.nn.Module):
        def forward(self,*a): return fn(*a)
    out=M()(*[x.clone() for x in xs]); outs=list(out) if isinstance(out,(tuple,list)) else [out]
    if any(o.is_floating_point() and not bool(torch.isfinite(o).all()) for o in outs): return None
    if any(o.numel()==0 or o.numel()>6000 for o in outs): return None
    res=m2m.convert(M().eval(),tuple(xs),backend='fx_importer',level='linalg-on-tensors')
    if not res.ok: raise RuntimeError('capture: '+'; '.join(res.diagnostics)[:200])
    raw=lambda t:t.contiguous().numpy().tobytes().hex()
    return dict(program=res.mlir_text,inputs=[raw(x) for x in xs],golden=[raw(o) for o in outs],shapes=[list(o.shape) for o in outs],note=str(note),in_shapes=[list(x.shape) for x in xs])

HEAD='module attributes {merlin_iface.version = "0.1", merlin_iface.target = "gemmini", merlin_iface.abi_version = "0.1"} {\n'
ty=lambda s,t='i8':f"tensor<{'x'.join(map(str,s))}x{t}>"
def readout(acc,count):
    q=lambda a,c:max(-128,min(127,round(Fraction(int(a),int(c)))))       # half to even, exact
    return np.array([q(a,c) for a,c in zip(acc.ravel(),count.ravel())],np.int8).reshape(acc.shape)
def windows(sizes,mode,k=None,s=None,p=None,out=None):
    """For each axis the list of (positions) of each output window, clipped to the input."""
    axes=[]
    for i,n in enumerate(sizes):
        if mode=='adaptive': axes.append([range(o*n//out[i],-(-(o+1)*n//out[i])) for o in range(out[i])])
        else: axes.append([range(o*s[i]-p[i],o*s[i]-p[i]+k[i]) for o in range((n+2*p[i]-k[i])//s[i]+1)])
    return axes
def pooled(op,r):
    import itertools
    n=1 if '1d' in op else 3 if '3d' in op else 2; back='backward' in op; ad='adaptive' in op; pre=[r.randint(1,3),r.randint(1,5)]
    size=[r.randint(2,20 if n<3 else 7) for _ in range(n)]; incl=False
    if ad: out=[r.randint(1,x) for x in size]; ax=windows(size,'adaptive',out=out); attr=''
    else:
        k=[r.randint(1,min(4,x)) for x in size]; s=[r.randint(1,3) for _ in size]; p=[r.randint(0,x//2) for x in k]; incl=r.random()<.5
        ax=windows(size,'window',k,s,p); out=[len(a) for a in ax]; full=math.prod(k)
        attr=f'kernel = {k}, stride = {s}, padding = {p}, count_include_pad = {str(incl).lower()}, '
    src,dst=(out,size) if back else (size,out)
    x=np.frombuffer(bytes(r.choice([0,127,128,255]) if r.random()<.15 else r.randrange(256) for _ in range(math.prod(pre+src))),np.int8).reshape(pre+src)
    if back:
        acc=np.empty(pre+dst,object); acc[...]=Fraction(0)
    else: acc=np.zeros(pre+dst,np.int64)
    cnt=np.ones(pre+dst,np.int64)
    for o in itertools.product(*map(range,out)):
        cells=[c for c in itertools.product(*(ax[i][o[i]] for i in range(n))) if all(0<=c[i]<size[i] for i in range(n))]
        count=full if incl else len(cells)
        if not count: return None
        if back:
            for c in cells: acc[(...,*c)]=acc[(...,*c)]+np.vectorize(lambda v:Fraction(int(v),count),otypes=[object])(x[(...,*o)])
        else: acc[(...,*o)]=sum(x[(...,*c)].astype(np.int64) for c in cells) if cells else 0; cnt[(...,*o)]=count
    y=np.array([max(-128,min(127,round(a))) for a in acc.ravel()],np.int8) if back else readout(acc,cnt)
    mode=('adaptive' if ad else 'window')+('_transpose' if back else '')
    return HEAD+f'''  %X0 = merlin_iface.tensor {{name = "X0", role = "input"}} : {ty(pre+src)}
  %Y0 = merlin_iface.window_sum %X0 {{name = "Y0", mode = "{mode}", {attr}layout = "nchw", readout_scale = 1.0 : f32, output_dtype = "i8"}} : ({ty(pre+src)}) -> {ty(pre+dst)}
}}
''',[x],[y],attr
def i8(r,s): return np.frombuffer(bytes(r.choice([0,127,128,255]) if r.random()<.15 else r.randrange(256) for _ in range(math.prod(s))),np.int8).reshape(s)
def other(op,r):
    if op.startswith('mean'):
        s=[r.randint(1,9) for _ in range(r.randint(2,4))]; d=sorted(r.sample(range(len(s)),r.randint(1,len(s)))) if op=='mean.dim' else list(range(len(s))); x=i8(r,s)
        acc=x.astype(np.int64).sum(tuple(d),keepdims=True); y=readout(acc,np.full(acc.shape,math.prod(s[i] for i in d)))
        return HEAD+f'''  %X0 = merlin_iface.tensor {{name = "X0", role = "input"}} : {ty(s)}
  %Y0 = merlin_iface.window_sum %X0 {{name = "Y0", mode = "reduce", dims = {d}, average = true, layout = "nchw", readout_scale = 1.0 : f32, output_dtype = "i8"}} : ({ty(s)}) -> {ty(y.shape)}
}}
''',[x],[y],d
    if op=='upsample_nearest2d.vec':
        s=[r.randint(1,9) for _ in range(3)]; k=[1,1,1]
        for i in r.sample(range(3),2): k[i]=r.randint(1,4)
        x=i8(r,s); y=x
        for i,m in enumerate(k): y=y.repeat(m,i)
        return HEAD+f'''  %X = merlin_iface.tensor {{name = "X", role = "input"}} : {ty(s)}
  %Y0 = merlin_iface.movement %X {{name = "Y0", form = "upsample", scales = {k}, output_dtype = "i8"}} : ({ty(s)}) -> {ty(y.shape)}
}}
''',[x],[y],k
    if op=='col2im':
        import torch
        k=[r.randint(1,3) for _ in 'hw']; st=[r.randint(1,3) for _ in 'hw']; pd=[r.randint(0,q//2) for q in k]; dl=[r.randint(1,2) for _ in 'hw']; out=[dl[i]*(k[i]-1)+1+r.randint(0,9) for i in (0,1)]
        L=math.prod((out[i]+2*pd[i]-dl[i]*(k[i]-1)-1)//st[i]+1 for i in (0,1)); c=r.randint(1,3); b=r.randint(1,2); x=i8(r,[b,c*k[0]*k[1],L])
        y=torch.nn.functional.fold(torch.tensor(x.astype(np.float64)),out,k,dl,pd,st).numpy().astype(np.int32)
        return HEAD+f'''  %X0 = merlin_iface.tensor {{name = "X0", role = "input"}} : {ty(x.shape)}
  %Y0 = merlin_iface.window_sum %X0 {{name = "Y0", mode = "fold", kernel = {k}, stride = {st}, padding = {pd}, dilation = {dl}, layout = "nchw", readout_scale = 1.0 : f32, output_dtype = "i32"}} : ({ty(x.shape)}) -> {ty(y.shape,'i32')}
}}
''',[x],[y],(k,st,pd,dl)
    if op=='convolution_backward':
        l,ci,co=r.choice([1,16,17,r.randint(1,30)]),r.randint(1,24),r.randint(1,20); X,D=i8(r,[l,ci]),i8(r,[l,co]); W=i8(r,[ci,co]); sc=2.0**-r.randint(6,14)
        gw=X.T.astype(np.int64)@D; gi=readout(W.astype(np.int64)@D.T.astype(np.int64),np.full((ci,l),int(1/sc))); gb=D.astype(np.int64).sum(0,keepdims=True)
        return HEAD+f'''  %Xcol = merlin_iface.tensor {{name = "Xcol", role = "input"}} : {ty([l,ci])}
  %dY = merlin_iface.tensor {{name = "dY", role = "input"}} : {ty([l,co])}
  %W = merlin_iface.tensor {{name = "W", role = "weight"}} : {ty([ci,co])}
  %xt = merlin_iface.movement %Xcol {{name = "xt", form = "permute", perm = [1, 0], output_dtype = "i8"}} : ({ty([l,ci])}) -> {ty([ci,l])}
  %dY_res = merlin_iface.resident_pack %dY {{layout = "packed_rhs"}} : ({ty([l,co])}) -> !merlin_iface.resident
  %acc_w = merlin_iface.matmul %xt, %dY_res : ({ty([ci,l])}, !merlin_iface.resident) -> !merlin_iface.acc<i32>
  %grad_weight = merlin_iface.commit %acc_w {{name = "grad_weight", epilogue = [], output_dtype = "i32"}} : (!merlin_iface.acc<i32>) -> {ty([ci,co],'i32')}
  %dyt = merlin_iface.movement %dY {{name = "dyt", form = "permute", perm = [1, 0], output_dtype = "i8"}} : ({ty([l,co])}) -> {ty([co,l])}
  %dyt_res = merlin_iface.resident_pack %dyt {{layout = "packed_rhs"}} : ({ty([co,l])}) -> !merlin_iface.resident
  %acc_i = merlin_iface.matmul %W, %dyt_res : ({ty([ci,co])}, !merlin_iface.resident) -> !merlin_iface.acc<i32>
  %grad_input = merlin_iface.commit %acc_i {{name = "grad_input", epilogue = ["acc_scale"], output_dtype = "i8", acc_scale = {sc!r} : f32}} : (!merlin_iface.acc<i32>) -> {ty([ci,l])}
  %grad_bias = merlin_iface.window_sum %dY {{name = "grad_bias", mode = "reduce", dims = [0], average = false, layout = "nchw", readout_scale = 1.0 : f32, output_dtype = "i32"}} : ({ty([l,co])}) -> {ty([1,co],'i32')}
}}
''',{'Xcol':X,'dY':D,'W':W},{'grad_weight':gw.astype(np.int32),'grad_input':gi,'grad_bias':gb.astype(np.int32)},sc
    if op=='div.Scalar/f32':        # the declared model: quantize to int8 at 1/64, divide, round and clamp once, scale back
        text=next(json.loads(l) for l in open(FORMS) if 'div.Scalar/look_050' in l)['program']; c=np.float32(scalar(r)); n=r.choice([1,6,16,17,64,r.randint(1,300)])
        if not np.isfinite(c) or c==0: return None
        old=re.search(r'value = ([-0-9.e+]+) : f(32|64)\}> \{[^\n]*aten.div.Scalar',text); assert old,'template'
        text=text.replace(old[0],old[0].replace(old[1],repr(float(c)) if 'e' not in repr(float(c)) or '.' in repr(float(c)) else repr(float(c)).replace('e','.0e'),1)).replace('11xf32',f'{n}xf32')
        q=lambda f:max(-128,min(127,round(f))); x=np.float32([r.choice([r.uniform(-2.6,2.6),r.randint(-300,300)/128,r.uniform(-1e6,1e6),0.0]) for _ in range(n)])
        y=np.float32([q(Fraction(q(Fraction(float(v))*64))/Fraction(float(c)))/64 for v in x])
        return text,[x],[y],float(c)
TORCH="""add.Scalar add.Tensor addmm alias as_strided bmm cat clone constant_pad_nd convolution copy cumsum diagonal div.Scalar expand fill.Scalar flip full full_like mm mul.Scalar neg permute reflection_pad1d reflection_pad2d reflection_pad3d relu repeat replication_pad2d replication_pad3d scalar_tensor select.int slice.Tensor split_with_sizes squeeze.dim squeeze.dims select_scatter slice_scatter sub.Scalar sub.Tensor sum.dim_IntList unsqueeze view _to_copy""".split()
POOL="_adaptive_avg_pool2d _adaptive_avg_pool2d_backward _adaptive_avg_pool3d adaptive_avg_pool1d avg_pool1d avg_pool2d avg_pool2d_backward avg_pool3d".split()
OTHER="mean mean.dim upsample_nearest2d.vec col2im convolution_backward div.Scalar/f32".split()
SCALARS="mul.Scalar div.Scalar add.Scalar sub.Scalar".split()
def job(a):
    op,dt,seed=a; name=f'{op}/{dt}/{seed.split("/")[-1]}'
    try:
        if dt=='q':
            for t in range(20):
                r=random.Random(f'{seed}/{t}'); m=(pooled if op in POOL else other)(op,r)
                if m: break
            p,x,y,note=m; named=isinstance(x,dict); h=lambda v:np.ascontiguousarray(v).tobytes().hex()
            return dict(name=name,op=op,program=p,inputs={k:h(v) for k,v in x.items()} if named else [h(v) for v in x],golden={k:h(v) for k,v in y.items()} if named else [h(v) for v in y],note=str(note))
        for t in range(20):
            try: c=capture(op,dt,f'{seed}/{t}')
            except NotImplementedError: c=None      # eager has no kernel for this dtype and these controls
            if c: return dict(name=name,op=op,**c)
        return dict(name=name,op=op,skip='no legal draw')
    except Exception as e: return dict(name=name,op=op,skip=f'{type(e).__name__}: {e}'[:300])
if __name__=='__main__':
    seed,count,out,workers=sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4])
    only=sys.argv[5].split(',') if len(sys.argv)>5 else None
    jobs=[(op,dt,f'{seed}/{op}/{dt}/{i}') for op in TORCH for dt in('int8','int32') for i in range(count*(5 if op in SCALARS else 1))]+[('_to_copy','bool',f'{seed}/_to_copy/bool/{i}') for i in range(count)]+[(op,'q',f'{seed}/{op}/{i}') for op in POOL+OTHER for i in range(2*count)]
    jobs=[j for j in jobs if not only or j[0] in only]
    with ProcessPoolExecutor(workers) as p: rows=list(p.map(job,jobs,chunksize=4))
    out.write_text(''.join(json.dumps(r)+'\n' for r in rows)); sk=[r for r in rows if 'skip' in r]
    print(len(rows)-len(sk),'programs of',len({r['op'] for r in rows if 'skip' not in r}),'operations;',len(sk),'skipped')
    for r in sk[:12]: print(' ',r['name'],r['skip'][:200])
