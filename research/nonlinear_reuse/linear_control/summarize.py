"""Frozen-rule descriptive summaries, preserving censored acquisition times."""
import json,csv,math,statistics,hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODES=('source_square','source_linear','source_unrelated','scratch_target','transfer_square','transfer_linear','transfer_unrelated')

def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def tvalue(m):return math.inf if m['first_gate'] is None else m['first_gate']

def report_time(v,cap):return f'>{cap}' if math.isinf(v) else int(v)

def main():
    models=[json.loads(p.read_text()) for p in sorted((ROOT/'models').glob('*.json'))]
    assert len(models)==35,len(models)
    runrows=[];histories=[]
    for m in models:
        row={k:v for k,v in m.items() if k not in ('history','inverse_variance','active_outputs')}
        row['active_outputs']=json.dumps(m['active_outputs']);row['inverse_variance']=json.dumps(m['inverse_variance'])
        runrows.append(row)
        for h in m['history']:histories.append(dict(run_id=m['run_id'],mode=m['mode'],seed=m['seed'],**h))
    csvwrite(ROOT/'runs.csv',runrows);csvwrite(ROOT/'history.csv',histories)
    grouped={mode:sorted([m for m in models if m['mode']==mode],key=lambda m:m['seed']) for mode in MODES}
    summary=[]
    for mode,ms in grouped.items():
        assert len(ms)==5
        times=[tvalue(m) for m in ms];cap=ms[0]['cap'];pre=ms[0]['pretraining_updates']
        target=[m['test_target_nmse'] for m in ms];old=[m['test_source_nmse'] for m in ms]
        secs=[m['training_seconds'] for m in ms]
        summary.append(dict(mode=mode,n=5,source_final_passes=sum(m['test_source_pass'] for m in ms),target_final_passes=sum(m['test_target_pass'] for m in ms),active_final_passes=sum(m['test_active_pass'] for m in ms),observed_val_passes=sum(math.isfinite(t) for t in times),median_acquisition_updates=report_time(statistics.median(times),cap),min_acquisition_updates=report_time(min(times),cap),max_acquisition_updates=report_time(max(times),cap),median_source_inclusive_updates=report_time(statistics.median(times)+pre,cap+pre),paired_times=json.dumps([None if math.isinf(t) else int(t) for t in times]),median_test_target_nmse=statistics.median(target),min_test_target_nmse=min(target),max_test_target_nmse=max(target),median_test_source_nmse=statistics.median(old),min_test_source_nmse=min(old),max_test_source_nmse=max(old),median_training_seconds=statistics.median(secs),min_training_seconds=min(secs),max_training_seconds=max(secs),phase_MAC_each=ms[0]['phase_training_MAC'],total_MAC_each=ms[0]['total_training_MAC']))
    csvwrite(ROOT/'summary.csv',summary)
    square=grouped['transfer_square'];linear=grouped['transfer_linear']
    pairs=[]
    for a,b,c,d in zip(square,linear,grouped['scratch_target'],grouped['transfer_unrelated'],strict=True):
        assert a['seed']==b['seed']==c['seed']==d['seed']
        ta,tb=tvalue(a),tvalue(b)
        win=None if math.isinf(ta) and math.isinf(tb) else ta<tb
        pairs.append(dict(seed=a['seed'],square=report_time(ta,6000),linear=report_time(tb,6000),scratch=report_time(tvalue(c),6000),unrelated=report_time(tvalue(d),6000),square_strict_win=win))
    csvwrite(ROOT/'paired_times.csv',pairs)
    sm=statistics.median([tvalue(m) for m in square]);lm=statistics.median([tvalue(m) for m in linear])
    ratio=None if math.isinf(sm) or math.isinf(lm) or lm==0 else sm/lm
    if math.isfinite(sm) and math.isfinite(lm):medcriterion=sm<=.8*lm
    elif math.isfinite(sm) and math.isinf(lm):medcriterion=True if sm<=.8*6000 else None
    elif math.isinf(sm) and math.isfinite(lm):medcriterion=False
    else:medcriterion=None
    wins=sum(p['square_strict_win'] is True for p in pairs);unknown=sum(p['square_strict_win'] is None for p in pairs)
    wincriterion=True if wins>=4 else False if wins+unknown<4 else None
    criteria=dict(square_source_5of5=all(m['test_source_pass'] for m in grouped['source_square']),linear_source_5of5=all(m['test_source_pass'] for m in grouped['source_linear']),square_target_atleast4of5=sum(m['test_target_pass'] for m in square)>=4,linear_target_atleast4of5=sum(m['test_target_pass'] for m in linear)>=4,median_atleast20pct_faster=medcriterion,paired_atleast4of5_strict_wins=wincriterion)
    verdict='FAIL' if any(v is False for v in criteria.values()) else 'UNCERTAIN' if any(v is None for v in criteria.values()) else 'PASS'
    decision=dict(hypothesis='related square improves target acquisition by >=20% versus relevant linear, with >=4/5 paired wins and competence gates',verdict=verdict,criteria=criteria,square_median=report_time(sm,6000),linear_median=report_time(lm,6000),square_over_linear_median_ratio=ratio,certain_paired_wins=wins,unknown_pairs=unknown,paired=pairs,interpretation='Descriptive control; neither PASS nor FAIL alone proves or rules out learned nonlinear subcircuit reuse.')
    (ROOT/'decision.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    equal=[]
    for mode in ('scratch_target','transfer_square','transfer_linear','transfer_unrelated'):
        for m in grouped[mode]:
            wanted=6000-m['pretraining_updates'];h=next(h for h in m['history'] if h['update']==wanted)
            equal.append(dict(mode=mode,seed=m['seed'],source_updates=m['pretraining_updates'],acquisition_updates=wanted,total_updates=6000,total_MAC=3*32*3*56*56*6000,val_target_nmse=h['val_target_nmse'],val_target_pass=h['val_target_nmse']<=.01))
    csvwrite(ROOT/'equal_budget.csv',equal)
    print(json.dumps(dict(decision=decision,summary=summary),ensure_ascii=False))

if __name__=='__main__':main()
