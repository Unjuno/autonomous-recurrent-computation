"""Rebuild the README figure using the two supplied CSVs."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def plot():
    with (ROOT/'summary.csv').open() as f:
        raw = {x['rule']:x for x in csv.DictReader(f)}
    with (ROOT/'sensitivity.csv').open() as f:
        probes = list(csv.DictReader(f))
    probe = [x for x in probes if x['decoder']=='refit' and x['rule']=='late']
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 420" role="img">',
             '<title>PS-ARC width 387. Median of 6 seeds on 8,192 windows.</title>',
             '<rect width="960" height="420" rx="10" fill="#f7faf9"/>',
             '<g font-family="Arial,sans-serif" fill="#142c3e">']

    def label(x,y,s,size=15,anchor='start',weight=400,color='#142c3e'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}" fill="{color}">{s}</text>')

    label(32,36,'PS-ARC 387   /   Next-symbol accuracy',23,weight=700)
    label(32,61,'Same 8,192 windows at each depth   ·   Median of 6 seeds   ·   Higher is better',15)
    panels = [('Network output', [
        ('Late', '#c34521', [float(raw['late'][f'acc{i}']) for i in range(4)]),
        ('Orbit', '#00766f', [float(raw['orbit'][f'acc{i}']) for i in range(4)])]),
        ('Late model, two ways to read it', [
        ('Network', '#c34521', [float(raw['late'][f'acc{i}']) for i in range(4)]),
        ('Linear probe', '#3057a5', [median(float(x[f'probe_acc{i}']) for x in probe)
                                      for i in range(4)])])]
    for j,(title,series) in enumerate(panels):
        left = 78+465*j
        label(left-40,102,title,19,weight=700)
        xs = [left+i*102 for i in range(4)]
        def y(v):
            return round(310-660*(v-.15),2)
        lines.append(f'<rect x="{xs[2]+51}" y="112" width="104" height="198" fill="#e5ecea"/>')
        for tick in (15,20,25,30,35,40,45):
            ordinate = y(tick/100)
            label(left-9,ordinate+5,f'{tick}%',13,'end')
            lines.append(f'<path d="M {left} {ordinate} h 410" stroke="#c7d6d5"/>')
        for x,d in zip(xs,[4,22,40,58]):
            label(x,333,str(d),15,'middle',600)
        for name,color,values in series:
            coords = ' '.join(f'{x},{y(v)}' for x,v in zip(xs,values))
            lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.5"/>')
            for x,v in zip(xs,values):
                lines.append(f'<circle cx="{x}" cy="{y(v)}" r="4.8" fill="{color}" stroke="white"/>')
            label(xs[-1]+10,y(values[-1])+5,f'{100*values[-1]:.1f}%',15,weight=700,color=color)
        label(left+132,358,'Autonomous preparation steps',14,'middle')
        label(left-34,388,series[0][0],16,weight=700,color=series[0][1])
        label(left+68,388,series[1][0],16,weight=700,color=series[1][1])
    label(480,409,'Shaded region = unseen depth. Diagnostic probes use 16,384 separate fitting windows per depth.',13,'middle')
    return '\n'.join(lines+['</g></svg>',''])


if __name__=='__main__':
    (ROOT/'depth.svg').write_text(plot())
