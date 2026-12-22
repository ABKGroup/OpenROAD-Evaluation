#!/usr/bin/env python3
"""Independently measure centerline length in the supplied routed Nangate45 DEFs."""
from pathlib import Path
from collections import Counter
import argparse,csv,gzip,hashlib,json,re,sys

def measure(path):
    """Read the restricted OpenROAD format in this release. Reject unknown route shapes."""
    route=path/'products/6_final.def.gz'
    digest=hashlib.sha256()
    layers=Counter()
    vias=segments=rects=nets=0
    dbu=expected=None
    active=ended=False
    with gzip.open(route,'rb') as f:
        for no,line in enumerate(f,1):
            digest.update(line)
            if not active:
                if line.startswith(b'UNITS DISTANCE MICRONS '):dbu=int(line.split()[3])
                if line.startswith(b'NETS '):
                    expected=int(line.split()[1])
                    active=True
                continue
            if line.startswith(b'END NETS'):
                active=False
                ended=True
                continue
            t=line.split()
            if not t:continue
            if t[0]==b'-':
                nets+=1
                if b'ROUTED' in t or b'FIXED' in t or b'COVER' in t:raise ValueError((route,no,line[:200]))
                continue
            if t[0]==b'NEW':i=1
            elif t[:2]==[b'+',b'ROUTED']:i=2
            elif t[0] in (b'(',b';') or t[:2]==[b'+',b'USE']:continue
            else:raise ValueError((route,no,line[:200]))
            if t[-1]==b';':t.pop()
            layer=t[i].decode()
            r=t[i+1:]
            if r[:1]==[b'TAPER']:r=r[1:]  # Width transition, no centerline displacement.
            if not re.fullmatch('metal(?:[1-9]|10)',layer) or r[0]!=b'(':
                raise ValueError((route,no,line[:200]))
            j=r.index(b')')
            if j not in (3,4):raise ValueError((route,no,line[:200]))
            x,y=int(r[1]),int(r[2])
            other=r[j+1:]
            if other[0]==b'(' and len(other) in (4,5) and other[-1]==b')':
                u=x if other[1]==b'*' else int(other[1])
                v=y if other[2]==b'*' else int(other[2])
                if x!=u and y!=v:raise ValueError((route,no,'non-orthogonal'))
                layers[layer]+=abs(x-u)+abs(y-v)
                segments+=1
            elif other[0].startswith(b'via') and len(other)==1:vias+=1
            elif other[0]==b'RECT':rects+=1
            else:raise ValueError((route,no,line[:200]))
    if not ended or expected!=nets or not dbu or not segments:raise ValueError((route,nets,expected))
    record=json.loads((path/'run.json').read_text())
    if record['result_sha256']['6_final.def']!=digest.hexdigest():raise ValueError('DEF hash')
    metrics=json.loads((path/'logs/5_2_route.json').read_text())
    log=(path/'logs/5_2_route.log').read_text(errors='replace').split('[INFO DRT-0198]')[-1]
    detail=dict((layer,int(um)) for layer,um in re.findall(r'Total wire length on LAYER (metal\d+) = (\d+) um\.',log))
    drt=metrics['detailedroute__route__wirelength']
    if int(re.findall(r'Total wire length = (\d+) um\.',log)[-1])!=drt:raise ValueError('length records')
    if len(detail)!=10 or not set(layers)<=detail.keys():raise ValueError('layer inventory')
    result=dict(run=path.name,def_sha256=digest.hexdigest(),units_per_um=dbu,nets=nets,segments=segments,
                patch_rectangles=rects,def_vias=vias,drt_vias=metrics['detailedroute__route__vias'])
    for layer,reference in [('total',drt),*sorted(detail.items(),key=lambda t:int(t[0][5:]))]:
        length=sum(layers.values()) if layer=='total' else layers[layer]
        yield dict(**result,layer=layer,def_dbu=length,def_um=length/dbu,drt_um=reference,
                   difference_um=(length-reference*dbu)/dbu)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('flow',nargs='*',type=Path,help='bundled records/flows/<id> directories, default all complete')
    a=p.parse_args()
    paths=a.flow or sorted(f.parent.parent for f in (Path(__file__).resolve().parents[1]/'records/flows').glob('*/products/6_final.def.gz'))
    if not paths:p.error('no routed products')
    out=None
    for path in paths:
        for row in measure(path):
            if out is None:
                out=csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator='\n')
                out.writeheader()
            out.writerow(row)
    return 0
if __name__=='__main__':sys.exit(main())
