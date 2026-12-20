from paired_score import *
from tempfile import TemporaryDirectory
def test(n):
    with TemporaryDirectory() as temp:
        root=Path(temp)
        x=list(range(110400000,110400000+n));i=list(range(111400000,111400128))
        (root/'schedule.json').write_text(json.dumps(dict(N=n,external=x,internal=i)))
        for name in ['main','standard','external']:
            ext=name=='external'
            with (root/(name+'.csv')).open('w',newline='') as h:
                w=csv.writer(h);w.writerow('pair seed family side result'.split())
                for f in x if ext else i:
                    for a in P['external_arms'] if ext else ['B-A']:
                        for s in [0] if a=='H0' else P['seeds']:
                            for c in [-1,1]:
                                w.writerow([a+'-Misty' if ext else a,s,f,c,'W' if a=='B' else 'D'])
        d=score(root)
        assert d['external']['H0']['D']==2*n and d['eligible_for_confirmation']
        assert d['contrasts']['B-A']['score']['lo']==.5 and d['high_minus_low']['point']==0
        p=root/'external.csv';r=p.read_text().splitlines()
        for bad in [r[:-1],r+[r[1]], [v.replace('B-Misty','Mix-Misty') for v in r]]:
            p.write_text('\n'.join(bad))
            try:score(root)
            except ValueError:pass
            else:raise RuntimeError('bad input not rejected')
        p.write_text('\n'.join(v.replace(',W',',D') for v in r))
        assert not score(root)['eligible_for_confirmation']
        print('OK',n,14*n+1024)
if __name__=='__main__':
    for n in P['external_profiles']:test(n)
