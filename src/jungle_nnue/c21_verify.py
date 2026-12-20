"""C21 replay audit. Run as a module in this repository with an archive directory."""
import json
from pathlib import Path
from .c21 import Game, Move, legal_moves, trigger, position_hash, require, f, read, prefix, digest
from .c21_metrics import tally


def verify(d):
    book=read(d/'book.json')['rows']
    count=120 if 'cohort' in book[0] else 32
    require(len(book)==count and len({x['seed'] for x in book})==count,'book')
    if count==120:
        for i,row in enumerate(book):
            require(row['cohort']==('control' if i%5==4 else 'loop') and row['tier']=='T100','cohort')
    result={}
    for row in book:
        key=row['id']
        g=read(d/'games'/(key+'.json'))
        game=Game.replay(g['log'])
        require(g['log']['moves'][:16]==row['log']['moves'] and len(game.moves)==16+len(g['turns']),'opening')
        for i,t in enumerate(g['turns'],16):
            require(t['move']==game.moves[i].to_list() and
                    t['actor']==('H0' if game.positions[i].side==row['side'] else row['tier']),'intervention')
        j=trigger(row,game)
        expected=j is not None and len(legal_moves(game.positions[j]))>=2
        require((d/'groups'/(key+'.json')).exists()==expected,'root missing')
        if expected:
            require(read(d/'groups'/(key+'.json'))['ply']==j,'trigger mismatch')
    result['natural']=len(book)
    seen=set()
    for path in sorted((d/'groups').glob('*.json')):
        x=read(path)
        key=x['id']
        r=read(d/'ranks'/(key+'.json'))
        t=read(d/'teachers'/(key+'.json'))
        parent=read(d/('references' if 'p' in key else 'games')/(x['family']+'.json'))
        g=prefix(parent['log'],x['ply'])
        p=g.position
        require(position_hash(p)==r['hash']==x['hash']==t['hash'] and p.side==x['side'],'root hash')
        require(f.sha256_file(d/'ranks'/(key+'.json'))==t['ranking_sha'],'ranking digest')
        require(sorted(a['move'] for a in r['rows'])==[m.to_list() for m in legal_moves(p)],'rank coverage')
        if r['depth']:
            layer=str(r['depth'])
            require(r['rows']==sorted(r['rows'],key=lambda a:(-a['layers'][layer],a['move'])),'rank order')
            for j,z in enumerate(r['rows'][:5],1):
                require(r['top']['S'+str(j)]==z['move'],'top')
        for a in x['rows']:
            require(a['id'] not in seen,'duplicate')
            seen.add(a['id'])
            b=read(d/'branches'/(a['id']+'.json'))
            obj=Game.replay(b['log'])
            require(obj.moves[:p.ply]==g.moves and obj.moves[p.ply].to_list()==a['move'],'prefix')
            require(b['result']==a['result']==b['log']['result']['winner']*p.side,'score')
            require(len(b['turns'])==len(obj.moves)-p.ply,'length')
            for i,turn in enumerate(b['turns'],p.ply):
                expected='forced' if i==p.ply else ('H0' if obj.positions[i].side==p.side else b['tier'])
                require(turn['actor']==expected and turn['move']==obj.moves[i].to_list(),'policy')
            for label in a['sources']:
                require(a['move']==dict(**r['top'],A=r['A'],T=t['choice']['move'])[label],'binding')
    require(len(seen)==len(list((d/'branches').glob('*.json'))),'orphan')
    result.update(branches=len(seen),references=0,roots=len(list((d/'ranks').glob('*.json'))))
    for path in (d/'references').glob('*.json'):
        x=read(path)
        Game.replay(x['log'])
        require(x['turns'][0]['move']==read(d/'teachers'/path.name)['choice']['move'],'reference')
        result['references']+=1
    require(tally(d)[2]==read(d/'summary.json'),'metrics')
    return result


if __name__=='__main__':
    import sys
    print(verify(Path(sys.argv[1])))
