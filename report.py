"""Collect Canny report data on ece006. Run from the repository root."""
import argparse, csv, os, subprocess, sys, hashlib, platform
from pathlib import Path
from statistics import median
from collections import defaultdict

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--threads',default='1,2,4,8,10')
p.add_argument('--cpus',default='0,2,4,6,8,10,12,14,16,18')
p.add_argument('--trials',type=int,default=11)
p.add_argument('--step',type=int,default=5)
p.add_argument('--limit',type=int,default=100)
p.add_argument('--dataset',type=Path,default=Path('build/div2k/DIV2K_valid_HR'))
p.add_argument('--figures',type=int,default=3,help='export first N images, 0 disables')
p.add_argument('--no-counters',action='store_true')
p.add_argument('images',type=Path,nargs='*')
a=p.parse_args()
threads=list(map(int,a.threads.split(',')))
cpus=a.cpus.split(',')
if min(threads+[a.trials,a.step,a.limit])<1 or max(threads)>len(cpus) or len(set(threads))!=len(threads) or a.figures<0:
    p.error('invalid counts or CPU list')
files=(a.images or [a.dataset/('%04d.png'%i) for i in range(801,901,a.step)])[:a.limit]
if len(set(i.stem for i in files))!=len(files): p.error('duplicate image stems')
for i in files:
    if not i.is_file(): p.error('missing '+str(i))
out=a.out
out.mkdir(parents=True,exist_ok=False)
fig=out/'figures'
fig.mkdir()
build=Path('build/report')
build.mkdir(parents=True,exist_ok=True)
# Instrument only a generated copy of the real pipeline. Fail if its timing points change.
src=Path('canny_pipeline.cpp').read_text()
for j,name in enumerate(['start','gradients_done','nonmax_done','hysteresis_done','finish']):
    key='    const auto '+name+' = '
    if src.count(key)!=1: sys.exit('Pipeline timing point changed: '+name)
    src=src.replace(key,'    report_mark(%d);\n'%j+key)
(build/'measured.cpp').write_text('void report_mark(int);\n'+src)
cmd=['cmake','-S','.','-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF','-DCANNY_REPORT=ON']
if os.environ.get('OpenCV_DIR'): cmd.append('-DOpenCV_DIR='+os.environ['OpenCV_DIR'])
subprocess.check_call(cmd)
subprocess.check_call(['cmake','--build',str(build),'--target','report_driver','-j','4'])
header='image width height threads trial method stage ms instructions cycles IPC useful_FLOPs'.split()
with (out/'info.txt').open('w') as log,(out/'trials.tsv').open('w') as raw:
    print(platform.node(),vars(a),file=log)
    print(subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),file=log)
    for im in files: print(hashlib.sha256(im.read_bytes()).hexdigest(),im,file=log)
    print(*header,sep='\t',file=raw,flush=True)
    def launch(t,m,items,export=False):
        mask=','.join(cpus[:t])
        args=['taskset','-c',mask,str(build/'report_driver'),str(m),str(t),
              str(1 if export else a.trials),str(int(t==1 and not a.no_counters and not export)),
              str(int(export)),str(fig)]+list(map(str,items))
        print('figures' if export else ['ours','matched','direct'][m],t,'threads',flush=True)
        print(' '.join(args),file=log,flush=True)
        env=dict(os.environ,OMP_DYNAMIC='FALSE',OMP_NUM_THREADS=str(t),OMP_PLACES='cores',OMP_PROC_BIND='close')
        if subprocess.call(args,stdout=subprocess.DEVNULL if export else raw,stderr=log,env=env):
            sys.exit((out/'info.txt').read_text()[-600:])
    for j,t in enumerate(threads):
        for k in range(3): launch(t,(j+k)%3,files)
    if a.figures: launch(1,0,files[:a.figures],True)

def summarize(source,target,keys,expected):
    groups=defaultdict(list)
    with (out/source).open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            groups[tuple(row[k] for k in keys)].append(row)
    if len(groups)!=13*len(threads)*(len(files) if source=='trials.tsv' else 1):
        sys.exit('Incomplete stage data')
    with (out/target).open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(keys+header[7:])
        for key,rows in groups.items():
            if len(rows)!=expected: sys.exit('Incomplete group '+str(key))
            values=[]
            for field in header[7:]:
                v=[float(r[field]) for r in rows if r[field]!='NA']
                values.append(median(v) if len(v)==expected else 'NA')
            w.writerow(list(key)+values)
            if target=='summary.tsv' and key[-1]=='total':
                print(*key,round(values[0],4),'ms')
summarize('trials.tsv','images.tsv',['image','width','height','threads','method','stage'],a.trials)
summarize('images.tsv','summary.tsv',['threads','method','stage'],len(files))
print('Saved',out)
