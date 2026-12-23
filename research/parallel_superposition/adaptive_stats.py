from adaptive_precision import *
def load(p):return list(csv.DictReader(open(p)))
def arr(rows,k):return np.asarray([float(r[k]) for r in rows])
def rng(x):return [float(np.min(x)),float(np.median(x)),float(np.max(x))]
def worst(r):return max(float(r['normal1']),float(r['normal2']))
def confusion(p,o):
    a=p>=.01;b=o>=.01
    return [int(np.sum(c&d)) for c,d in ((a,b),(a,~b),(~a,b),(~a,~b))]
def diagnose(a):
    p=arr(a,'predicted_rms') if 'predicted_rms' in a[0] else arr(a,'predicted')
    o=arr(a,'observed_rms') if 'observed_rms' in a[0] else arr(a,'ordinary')
    return dict(n=len(a),predicted=rng(p),observed=rng(o),log_correlation=float(np.corrcoef(np.log10(np.maximum(p,1e-15)),np.log10(np.maximum(o,1e-15)))[0,1]),confusion_TP_FP_FN_TN=confusion(p,o))
def main():
    r=load('adaptive_runs.csv');cal=load('adaptive_calibration.csv');audit=load('adaptive_slot_audit.csv')
    pairs=[];diagnostic={}
    for task in TASKS:
        d={(q['seed'],q['mode']):q for q in r if q['precision']=='float16' and q['task']==task}
        seeds=[str(i) for i in range(2401,2409)]
        for mode,control in [('adapt_update','periodic_update'),('adapt_time','random_time')]:
          aa=[d[s,mode] for s in seeds];bb=[d[s,'low'] for s in seeds];cc=[d[s,control] for s in seeds];hh=[d[s,'high'] for s in seeds]
          a,b,c,h=[np.array([worst(q) for q in a]) for a in [aa,bb,cc,hh]]
          ta,tb,th=[arr(a,'seconds') for a in [aa,bb,hh]]
          ratio=1-a/np.maximum(b,1e-30)
          passed=sum(int(q['passed']) for q in aa)
          basepass=sum(int(q['passed']) for q in bb)
          time_red=1-np.median(ta)/np.median(th)
          row=dict(task=task,mode=mode,control=control,pass_count=passed,low_pass_count=basepass,paired_improvement_vs_low_median=float(np.median(ratio)),paired_wins_vs_low=int(np.sum(a<b)),paired_wins_vs_control=int(np.sum(a<c)),median_time_reduction_vs_high=float(time_red),paired_time_reduction_vs_high_median=float(np.median(1-ta/th)),median_time_ratio_vs_low=float(np.median(ta)/np.median(tb)))
          row['full_primary_pass']=int(passed>=7 and passed>=basepass and time_red>=.30 and np.median(ratio)>=.20 and np.sum(a<c)>=6)
          pairs.append(row)
        arr_cal=[q for q in cal if q['task']==task and int(q['attempt'])<=SWITCH]
        diagnostic[task]={'calibration':diagnose(arr_cal)}
        for stage in ('initial','final_low'):
          a=[q for q in audit if q['task']==task and q['stage']==stage]
          s=arr(a,'selected');ran=arr(a,'random');o=arr(a,'ordinary')
          diagnostic[task][stage]=diagnose(a)|dict(selected_over_ordinary=rng(s/np.maximum(o,1e-30)),random_over_ordinary=rng(ran/np.maximum(o,1e-30)),wins_vs_random=int(np.sum(s<ran)),wins_vs_ordinary=int(np.sum(s<o)),random_wins_vs_ordinary=int(np.sum(ran<o)))
    write_csv('adaptive_decisions.csv',pairs)
    json.dump(diagnostic,open('adaptive_diagnostic_summary.json','w'),indent=2)
    ver=load('adaptive_verification.csv')
    print('verified max error',max(float(r['max_record_difference']) for r in ver),'literal pass count',sum(int(r['literal_pass']) for r in ver))
    print(json.dumps(diagnostic,indent=2));print(pairs)
if __name__=='__main__':main()
