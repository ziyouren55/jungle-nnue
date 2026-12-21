from tempfile import TemporaryDirectory
import json,csv
from score import results,PAIRS,S,Path
from streams import first_loop,roots,assign,expand,choose_families
from budget import decide
def test():
    assert first_loop(list(range(16))+list('abcdabcdabcda'))==(16,4,28)
    assert first_loop(list(range(16))+list('abcdabcdabcd')) is None
    assert roots('s',1,list(range(16))+list('abcdabcdabcdab'),range(16,29))['T']==28
    assert len(expand(list(range(17)),64))==64
    assert assign(list(range(16)),[88,99],[44])[1][-1]==88
    assert choose_families(range(4096))==choose_families(reversed(range(4096)))
    assert decide(86000)['selected']=='NONE'
    for x in decide(0)['profiles']:
        with TemporaryDirectory() as d:
            root=Path(d)
            B=dict(profile=x['profile'],external=list(range(x['N'])),main=list(range(1000,1000+x['low'])),standard=list(range(1000,1000+x['high'])))
            (root/'schedule.json').write_text(json.dumps(B))
            for tag in ['external','main','standard']:
                with (root/(tag+'.csv')).open('w',newline='') as h:
                    w=csv.writer(h);w.writerow('pair seed family side result'.split())
                    for f in B[tag]:
                        for a in (['D-Misty','W-Misty','U-Misty','T-Misty','H0-Misty'] if tag=='external' else PAIRS):
                            for s in ([0] if a=='H0-Misty' else S):
                                for c in [-1,1]:w.writerow([a,s,f,c,'W' if a=='T-Misty' else 'D'])
            z=results(root)
            assert z['differences']['T-U']['score']==[.5]*3 and all(z['numeric_checks_only'].values())
            assert z['external']['H0']['WDL']==[0,2*x['N'],0]
            p=root/'external.csv';r=p.read_text().splitlines()
            for w in (r[:-1],r+[r[1]]):
                p.write_text('\n'.join(w))
                try:results(root)
                except ValueError:pass
                else:raise AssertionError('bad games')
            print(x['profile'],x['total'],'ok')
if __name__=='__main__':test()
