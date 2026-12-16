"""Export C14 lightweight metrics after the frozen runs have been verified."""
from collections import Counter
from itertools import combinations
import json
from jungle_nnue.engine_v2_screen import ROOT, read, fingerprint, require, replay, Position, _family
from jungle_nnue.data.development import sha256_file
from jungle_nnue.restart_matches import _binding

BASE = ROOT/'artifacts/runs/rl-c14'


def diagnostic():
    import torch
    from jungle_nnue.c14_fit import SPEC, CP, record, RelationNetwork, PARENT, tensors, rows, supervised_rows, weight_hash
    from jungle_nnue.c4_training import scores
    torch.set_num_threads(1)
    net = RelationNetwork(SPEC,seed=1742)
    _,dev,_ = supervised_rows(ROOT,PARENT)
    batches = dict(teacher=tensors(dev,SPEC),mc=tensors([record(x,x['z']) for x in rows('dev')],SPEC))
    native = read(ROOT/'artifacts/runs/engine-search/simd-v2/protocol.json')
    models = read(BASE/'fit-v1/models.json')
    out = {}
    for name in ('M1','768','3072','8192','old'):
        path = CP if name=='M1' else BASE/'fit-v1'/name/'checkpoint.pt'
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        ref = native['models']['M1'] if name=='M1' else models[name]
        require(weight_hash(net)==read(_binding(ROOT,ref['source']))['provenance']['weights_sha256'],'weights')
        out[name]={}
        for group,batch in batches.items():
            s = scores(net,batch,None)
            out[name][group] = dict(count=len(batch[1]),ce=s['ce'],mean=s['mean_wld'],actual=s['actual_wld'])
    return out


def report():
    output = {}
    for name in ('budget','expand','explore','fit','eval'):
        folder = BASE/(name+'-v1')
        status = read(folder/'status.json')
        protocol = read(folder/'protocol.json')
        require(status['state']=='completed' and status['identity']==fingerprint(
            protocol if name=='fit' else protocol['binding']),'status')
        row = dict(seconds=status['used'],protocol_hash=sha256_file(folder/'protocol.json'),
                   revision=protocol.get('binding',protocol)['revision'])
        if name!='fit':
            info = read(folder/'summary.json')
            require(info['identity']==fingerprint(protocol),'summary')
            games = info.pop('games',[])
            if games:
                row['game_count'] = len(games)
            row.update(info)
            row['summary_sha256'] = sha256_file(folder/'summary.json')
            if name in ('budget','expand'):
                for budget,metrics in info['results'].items():
                    selected = [g for g in games if g['budget']==int(budget) and g['k'] in info['accepted']
                                and g['counts']['repeat']*2>=g['counts']['turns']]
                    metrics['high_repeat_wdl'] = [sum(g['outcome']==v for g in selected) for v in (1,0,-1)]
            if name=='eval':
                row['verified_decisions']=sum(g['turns'] for g in games)
                row['rejected']=sorted({g['family'] for g in games if g['overlap']})
        output[name]=row
    fit = BASE/'fit-v1'
    pools = read(fit/'pools.json')
    data = {arm:read(_binding(ROOT,r['ref'])) for arm,r in pools.items()}
    for arm,ds in data.items():
        require(len(ds)==len(set(r['family'] for r in ds))==4096,'duplicate')
        require(all(_family(Position.from_dict(r['state']))==r['family'] for r in ds),'board identity')
        if arm!='old':
            keys = [(r['phase'],r['game']//6,r['state']['side']) for r in ds]
            require(keys==[(r['phase'],r['game']//6,r['state']['side']) for r in data['768']]
                    and sum(k[-1] for k in keys)==0 and max(Counter(keys).values())<=16,'pairing')
    shared = {}
    for a,b in combinations(data,2):
        x = {fingerprint(r['state']):r['mc'] for r in data[a]}
        pairs = [(x[fingerprint(r['state'])],r['mc']) for r in data[b] if fingerprint(r['state']) in x]
        shared[a+'/'+b] = dict(shared=len(pairs),different=sum(u!=v for u,v in pairs))
    output['fit'].update(pools=pools,shared=shared,models=read(fit/'models.json'))
    directory = BASE/'explore-v1'
    group = [set(),set()]
    for k in output['explore']['accepted']:
        for i in range(4*k,4*k+4):
            item = read(directory/f'game-{i:03}.json')
            g = item['data']
            require(g['id']==i and g['run']==output['explore']['identity']
                    and fingerprint(g)==item['sha256'],'explore')
            for state in replay(g['log'])[16:-1]:
                if state['side']==(1 if (k+i)%2==0 else -1):
                    group[i%4//2].add(_family(Position.from_dict(state)))
    output['explore']['shared']=len(group[0]&group[1])
    output['explore']['only_explore']=len(group[1]-group[0])
    output['posthoc_dev'] = diagnostic()
    return output


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,indent=2,allow_nan=False))
