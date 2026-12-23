"""Prespecified clock controller. Uses elapsed overhead only, never scores or outcomes."""
from study import *
import traceback
from time import perf_counter
from statistics import mean

WIDTHS=(12,8,6,4)
INITIAL={'B':.005340,'LOCAL':.007205}
def setup(plan,cpus,modes,lanes,barrier):
    global estimates,control,boundary
    estimates=INITIAL.copy()
    control=plan['policy']=='reference'
    g.setup(plan,cpus,modes,lanes,barrier)
    boundary=[None,None]
    for e in g.engines.values():
        def run(*args,call=e._run):
            boundary[0]=perf_counter()
            ret=call(*args)
            boundary[1]=perf_counter()
            return ret
        e._run=run
    g.search=search

def search(p,seed,mode,cap=8192,clock=False,semantic=False):
    require(clock and not semantic,'clock only')
    engine=g.engines[seed,mode]
    limit=.1 if control else .1-estimates[mode]
    a=perf_counter()
    r=engine.search(p,time_limit=limit,max_nodes=2000000)
    b=perf_counter()
    d=r.to_dict()
    z=perf_counter()
    wall=z-a
    sec=d['seconds']
    gap=wall-sec
    if not control:
        estimates[mode]=(15*estimates[mode]+max(0,min(.020,gap)))/16
    require(d['root_restored'] and d['cache_stats']['restored'] and d['completed_depth']>0 and
          d['iterations'][-1]['value']==d['value'] and d['pv'][0]==d['move'] and
          d['tt_capacity']==50000 and d['den_extension_plies']==2 and 0<d['nodes']<=2000000 and
          d['stop_reason'] in ('max_depth','node_budget','proven_win','proven_loss','time_budget') and
          a<=boundary[0]<boundary[1]<=b<=z and sec>0,'clock decision')
    kind=d['stop_reason'] if d['stop_reason'].startswith('proven') else 'exact'
    g.probability(d['value'],kind)
    return dict(actor=mode,side=p.side,depth=d['completed_depth'],v=d['value'],kind=kind,
              move=d['move'],nodes=d['nodes'],evals=d['evaluations'],reason=d['stop_reason'],
              pv=d['pv'],den=d['extension_triggers'],seconds=sec,wall=wall,
              budget=limit,python_before=boundary[0]-a,native_extra=boundary[1]-boundary[0]-sec,
              python_after=b-boundary[1],to_dict=z-b)

def ms(xs):
    a=np.array(xs)*1000
    return dict(mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),
                p99=float(np.percentile(a,99)),maximum=float(a.max()))

def stats(tag):
    docs=list(j.records(tag))
    stats={}
    for m in ('B','LOCAL'):
        ts=[t for d in docs for t in d['turns'] if t['actor']==m]
        stats[m]=dict(n=len(ts),nodes=mean(t['nodes'] for t in ts),depth=mean(t['depth'] for t in ts),
            reasons=Counter(t['reason'] for t in ts),over100=sum(t['wall']>.1 for t in ts),
            over110=sum(t['wall']>.110 for t in ts),internal_over100=sum(t['seconds']>.1 for t in ts),
            **{k:ms([t[k] for t in ts]) for k in ('seconds','wall','budget','python_before','native_extra','python_after','to_dict')})
    delta=stats['LOCAL']['wall']['mean']-stats['B']['wall']['mean']
    return dict(tag=tag,modes=stats,delta_ms=delta,valid=abs(delta)<=1 and
                all(q['wall']['p95']<=110 for q in stats.values()))

def binding(book,policy):
    plan=bind(book)
    plan['policy']=policy
    plan['run_id']=sha(dump([plan['run_id'],policy,sha(Path(__file__).read_bytes())]))
    return plan

def main():
    j.setup=setup
    book=freeze()
    require((W/'stages/LOCAL-1/complete.json').exists(),'pilot pending')
    evals=[]
    seal(W/'clock-plan.json',dict(widths=list(WIDTHS),p95=110,max_mean_diff=1,initial=INITIAL,
             alpha=1/16,max_sample=.020,reference=100,phase='holdout clocks only',
             bootstrap_seed=319104,resamples=20000,book=sha(dump(book)),code=sha(Path(__file__).read_bytes())))
    for policy in ('reference','adjusted'):
        plan=binding(book,policy)
        for width in WIDTHS:
            tag=policy+'-'+str(width)
            j.stage_run(plan,book,'calibration',tag,width)
            x=stats(tag)
            require(all(v['n']==96 for v in x['modes'].values()),'calibration coverage')
            evals.append(x)
            print(tag,x['valid'],x['delta_ms'],flush=True)
    eligible=[w for w in WIDTHS if next(x for x in evals if x['tag']==f'adjusted-{w}')['valid']]
    width=max(eligible,default=None)
    seal(W/'calibration.json',dict(chosen=width,trials=evals))
    if width is None:
        return status('failed_calibration')
    status('clock_matches',width=width)
    j.stage_run(plan,book,'clock','clock',width)
    actual=stats('clock')
    seal(W/'clock-time.json',actual)
    status('clock_complete',width=width,valid=actual['valid'])
if __name__=='__main__':
    try: main()
    except BaseException:
        status('interrupted',error=traceback.format_exc()[-2000:])
        raise

