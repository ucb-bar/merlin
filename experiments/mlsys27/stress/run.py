#!/usr/bin/env python3
"""run.py PKG PROGRAMS.jsonl OUT.json WORKERS: compile each program with PKG, run it on Spike with this file's own C driver,
and compare every output byte.  Uses no Merlin or h193 grading code.  Also counts what the CPU executed inside the kernel."""
import collections,json,os,re,subprocess,sys,tempfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
L='/scratch/agustin/projects/oscar-merlin/third_party/llvm-install/bin/'; G='/scratch2/loren/conda/pkgs/riscv-tools-1.0.6-0_h1234567_g56c29e0/riscv-tools/bin/riscv64-unknown-elf-'
S='/scratch/loren/core-aten-snap/phase1-prep/toolchain/.conda-env/riscv-tools/bin/spike'; X='/scratch/loren/s4rehearsal/extension/libgemmini.so'
RT=Path('/scratch2/loren/aws/m27-fix/fastconv/bench/tools/rt'); SIZE=dict(i8=1,i16=2,i32=4,i64=8,f32=4,i1=1)
pkg=Path(sys.argv[1]).resolve(); man=yaml.safe_load((pkg/'manifest.yaml').read_text())
ENV=dict(os.environ,PATH='/scratch/loren/core-aten-snap/venvs/merlin-wtC/bin:'+L+':'+os.environ['PATH'],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1')
def sh(argv,**k): return subprocess.run([str(a) for a in argv],capture_output=True,env=ENV,timeout=k.pop('t',120),**k)
def fail(p): return (p.stderr.decode(errors='replace').strip().splitlines() or ['no message'])[-1][:300]
def one(c):
    if 'skip' in c: return dict(name=c['name'],outcome='skipped')
    r=dict(name=c['name'],op=c['op'],note=c['note'][:120],shapes=c.get('in_shapes'))
    try:
        with tempfile.TemporaryDirectory(prefix='stress-') as t: r.update(work(c,Path(t)))
    except subprocess.TimeoutExpired as e: r.update(outcome='timeout',why=str(e.cmd[0])[-40:])
    except Exception as e: r.update(outcome='error',why=f'{type(e).__name__}: {e}'[:300])
    return r
def work(c,d):
    (d/'p.mlir').write_text(c['program']); cmds=man['commands']; tool=str(pkg/man['entrypoints']['tool']); sub=lambda a:a.format(tool=tool,input_mlir=d/'p.mlir',output_json=d/'cb.json')
    if 'emit_analysis_bundle' in cmds:
        p=sh(map(sub,cmds['emit_analysis_bundle']['argv']))
    else:
        p=sh(map(sub,cmds['emit_command_buffer']['argv']))
        if not p.returncode: p=sh(map(sub,cmds['lower_target_to_llvm']['argv']))
    cb=json.loads((d/'cb.json').read_text()) if (d/'cb.json').exists() else {}
    if cb.get('declined'): return dict(outcome='declined',why=json.dumps(cb['declined'])[:300])
    if p.returncode: return dict(outcome='compiler failed',why=fail(p))
    (d/'k.mlir').write_bytes(p.stdout); tensors=cb['tensors']; abi=cb.get('kernel_abi') or {}; dst=[c['operands']['dst'] for c in cb['commands'] if c.get('operands',{}).get('dst')]
    if abi.get('kind')=='whole_program': args=[(a['tensor'],a['access']) for a in abi['args']]
    else:       # ABI v2: inputs in tensor order, then the published results in command order
        final=list(dict.fromkeys([t for t in dst if tensors.get(t,{}).get('role')=='output']+[n for n,t in tensors.items() if t.get('role')=='output']))
        args=[(n,'read') for n,t in tensors.items() if t.get('role') in('input','weight','bias','scale') and n not in dst]+[(n,'write') for n in final]
    ins=[n for n,k in args if k=='read']; outs=abi.get('outputs') or [n for n,k in args if k!='read']
    if not all(o in tensors for o in outs): return dict(outcome='interface',why=str(outs))
    given,gold=c['inputs'],c['golden']
    given=dict(zip(ins,given)) if isinstance(given,list) else given; gold=dict(zip(outs,gold)) if isinstance(gold,list) else gold
    if set(given)!=set(ins) or set(gold)!=set(outs): return dict(outcome='interface',why=f'{ins} {outs} vs {list(given)} {list(gold)}')
    body=['typedef unsigned char u8; void console_init(void); void htif_putc(char); void htif_puts(const char*); void htif_exit(int);','extern void kernel_entry('+','.join(['void*']*len(args))+');',
      'static void hex(const u8*p,unsigned long n){static const char h[]="0123456789abcdef";while(n--){htif_putc(h[*p>>4]);htif_putc(h[*p&15]);p++;}htif_putc(10);}']
    size={}
    for i,a in enumerate(args):
        t=tensors[a[0]]; n=SIZE[t['dtype']]
        for e in t['shape']: n*=e
        size[a[0]]=n; data=bytes.fromhex(given[a[0]]) if a[0] in given else None
        if data is not None and len(data)!=n: return dict(outcome='interface',why=f"{a[0]} holds {n} bytes, the program gives {len(data)}")
        # 64 guard bytes on each side catch a write outside the tensor; outputs start as garbage.
        fill=','.join(map(str,b'\xa5'*64+(data if data is not None else b'\x5a'*n)+b'\xa5'*64)); body.append(f'static u8 b{i}[{n+128}] __attribute__((aligned(64)))={{{fill}}};')
    body.append('int main(void){console_init();kernel_entry('+','.join(f'b{i}+64' for i in range(len(args)))+');__asm__ volatile("fence");')
    body+=[f'hex(b{i},{size[a[0]]+128});' for i,a in enumerate(args)]+['htif_puts("END\\n");htif_exit(0);return 0;}']
    (d/'m.c').write_text('\n'.join(body))
    p=sh([L+'mlir-translate','--mlir-to-llvmir',d/'k.mlir','-o',d/'k.ll'])
    if p.returncode: return dict(outcome='bad artifact',why=fail(p))
    p=sh([L+'clang-23','--target=riscv64-unknown-elf','-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-O2','-ffreestanding','-fno-builtin','-c',d/'k.ll','-o',d/'k.o'])
    if p.returncode: return dict(outcome='bad artifact',why=fail(p))
    p=sh([G+'gcc','-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-O1','-ffreestanding','-fno-builtin','-nostdlib','-nostartfiles','-static','-T',RT/'link.ld','-I',RT,RT/'crt.S',d/'m.c',RT/'htif.c',RT/'libc_min.c',d/'k.o','-o',d/'e','-Wl,--start-group','-lm','-lgcc','-Wl,--end-group'])
    if p.returncode: return dict(outcome='link',why=fail(p))
    own={l.split()[-1] for l in sh([G+'nm',d/'k.o']).stdout.decode().splitlines() if l.split()[-2] in 'Tt'}
    ranges=[(int(q[0],16),int(q[0],16)+int(q[1],16)) for q in (l.split() for l in sh([G+'nm','-S',d/'e']).stdout.decode().splitlines()) if len(q)==4 and q[3] in own]
    with open(d/'log','wb') as log: p=subprocess.run([S,'-l','--isa=rv64gc','-p1',f'--extlib={X}','--extension=gemmini','-m0x80000000:2147483648',d/'e'],stdout=subprocess.PIPE,stderr=log,stdin=subprocess.DEVNULL,timeout=120)
    n=collections.Counter()
    with open(d/'log','rb') as log:
        for m in re.finditer(rb'0x([0-9a-f]{16}) \(0x([0-9a-f]+)\)',log.read()):
            pc,w=int(m[1],16),int(m[2],16)
            if any(a<=pc<b for a,b in ranges):
                o=w&127 if w&3==3 else 0; n['device' if o==0x7b else 'float' if o in(0x43,0x47,0x4b,0x4f,0x53) else 'muldiv' if o in(0x33,0x3b) and w>>25==1 else 'other']+=1
    lines=p.stdout.decode(errors='replace').split('\n'); elements=max(1,sum(size[o]//SIZE[tensors[o]['dtype']] for o in outs)); res=dict(device=n['device'],cpu_float=n['float'],cpu_muldiv=n['muldiv'],cpu_other=n['other'],elements=elements)
    if 'END' not in lines or len(lines)<len(args): return dict(res,outcome='crashed',why=f'rc {p.returncode}: '+' '.join(lines)[-200:])
    lines=lines[lines.index('END')-len(args):]
    for a,line in zip(args,lines):
        got,name=bytes.fromhex(line),a[0]; mid=got[64:-64]
        if got[:64]+got[-64:]!=b'\xa5'*128: return dict(res,outcome='wrote outside',why=name)
        if name in given and mid!=bytes.fromhex(given[name]): return dict(res,outcome='changed an input',why=name)
        if name in gold and mid!=bytes.fromhex(gold[name]):
            w=SIZE[tensors[name]['dtype']]; want=bytes.fromhex(gold[name]); bad=[i for i in range(0,len(want),w) if mid[i:i+w]!=want[i:i+w]]
            return dict(res,outcome='WRONG',why=f'{name}: {len(bad)} of {len(want)//w} elements, first at {bad[0]//w}: got {mid[bad[0]:bad[0]+w].hex()} want {want[bad[0]:bad[0]+w].hex()}')
    return dict(res,outcome='exact' if n['device'] else 'exact, no device instruction')
rows=[json.loads(l) for l in open(sys.argv[2])]; t0=time.time()
with ThreadPoolExecutor(int(sys.argv[4])) as p: out=list(p.map(one,rows))
Path(sys.argv[3]).write_text(json.dumps(out,indent=0)); print(pkg.name,f'{time.time()-t0:.0f}s',dict(collections.Counter(o['outcome'] for o in out)))
ok=[o for o in out if o['outcome']=='exact']; print('CPU float instructions in',sum(o['cpu_float']>0 for o in ok),'of',len(ok),'exact runs; most multiplies/divides per element',max((round(o['cpu_muldiv']/o['elements'],2),o['name']) for o in ok) if ok else '')
g=collections.defaultdict(list)
for o in out:
    if o['outcome'] not in('exact','skipped'): g[o['outcome'],o['op']].append(o)
for (k,op),v in sorted(g.items()): print(f'{k:22} {op:24} {len(v):4}  {v[0]["name"]} {v[0]["note"]} | {v[0].get("why","")[:230]}')
