"""Check P/T addresses and actual deployed evaluations before using teacher probes."""
from dataclasses import replace
from .c20_history import e, f, OUT, read, save, require, Position, Move, legal_moves, can_capture
from .engine.context import observation
from .pikafish_transfer import relations_v3 as rel
from .pikafish_transfer.features import reflect_board


def trace(p):
    rec=observation(p)
    weights=f.portable['H0']
    spec=weights.spec
    require(spec==dict(mode='terrain',mirror=True,hidden=512),'deployed spec')
    ref=weights.extract(rec,spec)
    detail=[]
    for board in (rec['board'],rel.opposite_board(rec['board'])):
        b,mirrored=rel.canonical_board(board)
        keys=[]
        for raw in rel.relationship_edges(b):
            canonical=rel.canonical_key(raw)
            key=rel.shared_key(canonical,'terrain')
            row=rel.table('terrain').indices[key]
            keys.append(dict(edge=raw,original=rel.vocabulary('both').index(raw),
                             canonical=canonical,key=key,row=row,id=row+1008))
        detail.append(dict(keys=keys,mirrored=mirrored))
    networks={}
    for name in e.PLAYERS:
        weights=f.portable[name]
        native=f.searchers[name].evaluator.trace(p)
        require(weights.spec==spec and [list(v) for v in ref.views]==native['views']
                and list(ref.context)==native['context'] and list(ref.mirrored)==native['mirrored'],'IDs '+name)
        error=max(abs(x-y) for x,y in zip(weights.predict(rec),native['probabilities']))
        require(error<=1e-12,'WLD '+name)
        networks[name]=dict(error=error,wld=native['probabilities'])
    return dict(state=p.to_dict(),views=ref.views,detail=detail,networks=networks)


def run():
    e.setup()
    cases={}
    for label,rat,cat in [('A',9,2),('B',16,9),('C',51,58),('D',16,2),('E',9,42)]:
        b=[0]*63
        b[rat],b[cat],b[6],b[62]=-1,2,-6,6
        probes=[]
        for flip in [False,True]:
            for swap in [False,True]:
                board=reflect_board(b) if flip else tuple(b)
                if swap:
                    board=rel.opposite_board(board)
                s=1 if swap else -1
                x,y=board.index(s),board.index(-2*s)
                p=Position(board,s,25,11)
                edges=rel.relationship_edges(board)
                data=trace(p)
                for i,j,a,key in [(x,y,s,'forward'),(y,x,-s,'reverse')]:
                    ok=can_capture(board,i,j)
                    require(ok==(Move(i,j) in legal_moves(replace(p,side=a)))==
                            any(k[2]==i and k[5]==j for k in edges),'edge')
                    data[key]=ok
                require(data['forward']==(label=='A') and data['reverse']==(label in 'ABC'),'fixture '+label)
                data.update(edges=edges,swap=swap,flip=flip)
                probes.append(data)
        cases[label]=probes
    save('features/fixtures.json',dict(spec=f.portable['H0'].spec,table=dict(rel.table('terrain').contract),cases=cases))
    samples={k:trace(Position.from_dict(v)) for k,v in read(OUT/'samples.json').items()}
    save('features/regression.json',samples)
    for label,ps in cases.items():
        print(label,ps[0]['forward'],ps[0]['reverse'],[[k['id'] for k in d['keys']] for d in ps[0]['detail']])
    print('regression',len(samples))


if __name__=='__main__':
    run()
