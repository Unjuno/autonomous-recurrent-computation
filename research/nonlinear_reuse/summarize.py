"""Summarize every run, keeping interval observation and right censoring explicit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import csv,json,statistics,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def gate_stat(rs,key='first_gate'):
    vals=[float('inf') if r[key] is None else r[key] for r in rs]
    median=statistics.median(vals)
    finite=[v for v in vals if math.isfinite(v)]
    return dict(gate_median=None if not math.isfinite(median) else median,gate_median_censored=not math.isfinite(median),gate_count=len(finite),gate_values=json.dumps([r[key] for r in rs]),gate_min=min(finite) if finite else None,gate_max_observed=max(finite) if finite else None)

def main():
    allruns=[json.loads(p.read_text()) for p in sorted((ROOT/'models').glob('*.json'))]
    assert len(allruns)==198,len(allruns)
    runs=[];history=[];budget=[];summary=[]
    for r in allruns:
        one={k:v for k,v in r.items() if k not in ('history','inverse_variance','active_outputs')}
        one['active_outputs']=json.dumps(r['active_outputs']);one['inverse_variance']=json.dumps(r['inverse_variance']);runs.append(one)
        for h in r['history']:history.append({**{k:r[k] for k in ('run_id','stage','N','seed','mode')},**h})
        if not r['mode'].startswith('source'):
            total=math.floor(6000*(14/r['N'])**2);phase=total-r['pretraining_updates']
            candidates={h['update']:h for h in r['history']}
            for comparison,idx in [('equal_total_MAC_N14_6000',phase),('equal_total_updates_within_width',6000-r['pretraining_updates']),('equal_acquisition_updates',6000)]:
                valid=idx>=0 and idx in candidates
                base={k:r[k] for k in ('run_id','stage','N','seed','mode')}
                base.update(comparison=comparison,available=valid,phase_updates=idx if valid else None,total_updates=(idx+r['pretraining_updates']) if valid else None,training_MAC=3*32*3*r['N']**2*(idx+r['pretraining_updates']) if valid else None)
                if valid:base.update({k:candidates[idx][k] for k in ('val_source_nmse','val_target_nmse','active_gate')})
                budget.append(base)
    keys=sorted(set((r['stage'],r['N'],r['mode']) for r in allruns))
    for stage,n,mode in keys:
        rs=sorted([r for r in allruns if (r['stage'],r['N'],r['mode'])==(stage,n,mode)],key=lambda r:r['seed'])
        s=dict(stage=stage,N=n,P=n*n,mode=mode,n_seeds=len(rs),**gate_stat(rs))
        for key in ('test_source_nmse','test_target_nmse','test_continuation8_nmse','elapsed_seconds','training_seconds'):
            a=[r[key] for r in rs];s[key+'_median']=statistics.median(a);s[key+'_min']=min(a);s[key+'_max']=max(a)
        for key in ('test_active_pass','test_source_pass','test_target_pass','test_continuation8_pass','lost_gate_after_pass'):
            s[key+'_count']=sum(r[key] for r in rs)
        s['gate_phase_MAC_median']=None if s['gate_median'] is None else 3*32*3*n*n*s['gate_median']
        s['gate_total_MAC_median']=None if s['gate_median'] is None else 3*32*3*n*n*(s['gate_median']+rs[0]['pretraining_updates'])
        summary.append(s)
    decisions=[]
    for stage,n in sorted(set((r['stage'],r['N']) for r in allruns)):
        group=[r for r in allruns if r['stage']==stage and r['N']==n]
        by={m:sorted([r for r in group if r['mode']==m],key=lambda r:r['seed']) for m in set(r['mode'] for r in group)}
        source_ok=all(r['test_source_pass'] for m in ('source_related','source_unrelated') for r in by[m])
        modes=('transfer_related','scratch_target','transfer_unrelated');needed=2 if stage=='explore' else 4
        final_ok=all(sum(r['test_target_pass'] for r in by[m])>=needed for m in modes)
        vals={m:[r['first_gate'] if r['first_gate'] is not None else float('inf') for r in by[m]] for m in modes}
        med={m:statistics.median(v) for m,v in vals.items()}
        bothwins=sum(a<b and a<c for a,b,c in zip(*(vals[m] for m in modes)))
        decidable=all(math.isfinite(v) for v in med.values())
        med_ok=decidable and med['transfer_related']<=.8*med['scratch_target'] and med['transfer_related']<=.8*med['transfer_unrelated']
        # A known failed prerequisite takes precedence over a censored comparison.
        if not source_ok or not final_ok or bothwins<needed:decision='FAIL'
        elif not decidable:decision='UNCERTAIN'
        else:decision='PASS' if med_ok else 'FAIL'
        decisions.append(dict(stage=stage,N=n,hypothesis='H2_transfer',decision=decision,all_source_final_pass=source_ok,required_target_final_counts_met=final_ok,paired_related_beats_both=bothwins,paired_required=needed,median_related=None if not math.isfinite(med[modes[0]]) else med[modes[0]],median_scratch=None if not math.isfinite(med[modes[1]]) else med[modes[1]],median_unrelated=None if not math.isfinite(med[modes[2]]) else med[modes[2]],medians_decidable=decidable))
    write_csv(ROOT/'runs.csv',runs);write_csv(ROOT/'summary.csv',summary);write_csv(ROOT/'history.csv',history);write_csv(ROOT/'budget_comparisons.csv',budget);write_csv(ROOT/'decisions.csv',decisions)
    print(json.dumps(dict(runs=len(runs),cells=len(summary),decisions=decisions),indent=2))
    try:plot(summary,allruns)
    except ImportError as exc:print('Plot not generated:',str(exc))

def plot(summary,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'scratch_target':'#6e7886','transfer_related':'#187f82','transfer_unrelated':'#c15e43'}
    names={'scratch_target':'Scratch','transfer_related':'Related pretrain','transfer_unrelated':'Unrelated pretrain'}
    fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for idx,n in enumerate((14,56)):
        for j,mode in enumerate(colors):
            row=next(s for s in summary if s['stage']=='confirm' and s['N']==n and s['mode']==mode)
            x=idx+(j-1)*.22;med=row['gate_median'];value=6500 if med is None else med
            axs[0].bar(x,value,width=.19,color=colors[mode],label=names[mode] if idx==0 else None,alpha=.88 if med is not None else .25,hatch=None if med is not None else '//')
            if med is None: axs[0].text(x,6650,'>6000',ha='center',fontsize=8)
            vals=[r['first_gate'] for r in runs if r['stage']=='confirm' and r['N']==n and r['mode']==mode]
            for k,v in enumerate(vals):axs[0].scatter(x+(k-2)*.018,6500 if v is None else v,s=14,color='black',marker='x' if v is None else 'o',zorder=4)
    axs[0].axhline(6000,color='#999999',ls='--',lw=1);axs[0].set_ylim(0,7600);axs[0].set_xticks([0,1],['N=14','N=56']);axs[0].set_ylabel('Acquisition updates to validation NMSE <= .01');axs[0].set_title('Fixed target: 0.5 u^4, time 3\nFresh confirmation; crosses denote censoring');axs[0].legend(fontsize=8,loc='upper right')
    for mode in colors:
        ns=[14,28,56,112]
        ss=[next(s for s in summary if s['stage']=='explore' and s['N']==n and s['mode']==mode) for n in ns]
        vals=[s['gate_total_MAC_median'] for s in ss]
        axs[1].plot(ns,vals,'o-',color=colors[mode],label=names[mode])
    axs[1].set_xscale('log',base=2);axs[1].set_yscale('log');axs[1].set_xticks([14,28,56,112],['14','28','56','112']);axs[1].set_ylabel('Source-inclusive training MAC to first gate');axs[1].set_xlabel('Width N');axs[1].set_title('Wider is not cheaper in this study\nExploration medians, 3 paired seeds')
    retained_modes=['transfer_related','retain_related','joint_related'];x=np.arange(len(retained_modes))
    for idx,n in enumerate((14,56)):
        rs=[next(s for s in summary if s['stage']=='confirm' and s['N']==n and s['mode']==mode) for mode in retained_modes]
        vals=[s['test_source_pass_count']/s['n_seeds'] for s in rs]
        axs[2].bar(x+(idx-.5)*.32,vals,width=.3,label=f'N={n}',color=['#187f82','#80b8b1'][idx])
    axs[2].set_xticks(x,['Target only\nfrom related','Old + new\nfrom related','Old + new\nfrom scratch']);axs[2].set_ylim(0,1.15);axs[2].set_ylabel('Final old-task pass fraction');axs[2].set_title('Old-output reward preserves this task\nUnrewarded u^8 continuation: 0/154 passes');axs[2].legend(fontsize=8)
    fig.suptitle('ARC nonlinear capacity and transfer | fixed dense recurrence | FP64, batch 32',fontsize=14)
    fig.savefig(ROOT/'overview.png',dpi=170);fig.savefig(ROOT/'overview.pdf');plt.close(fig)

if __name__=='__main__':main()
