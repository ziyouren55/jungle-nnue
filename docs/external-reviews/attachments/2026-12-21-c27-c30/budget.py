"""Run after training, before any C30 official result. Times in wall seconds."""
import argparse,json,math

def schedule(n,l,h):
    return dict(N=n,low=l,high=h,external_games=n*18,main_games=l*16,standard_games=h*16,total=n*18+16*(l+h))
def decide(elapsed,ext=3.084,low=.735,high=4.968,limit=86400):
    if not all(math.isfinite(v) and v>0 for v in (ext,low,high,limit)) or not 0<=elapsed<=limit:raise ValueError('times')
    plans=[]
    for name,n,l,h in [('L',256,128,32),('M',192,96,32),('S',128,64,16)]:
        x=schedule(n,l,h)
        eta=x['external_games']*ext+x['main_games']*low+x['standard_games']*high
        plans.append(dict(profile=name,**x,wall_h=round(eta/3600,3),fits=elapsed+1.25*eta+3600<=limit))
    return dict(profiles=plans,selected=next((p['profile'] for p in plans if p['fits']),'NONE'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in [('elapsed',0),('ext',3.084),('low',.735),('high',4.968),('limit',86400)]:
        p.add_argument('--'+k,type=float,default=v)
    print(json.dumps(decide(**vars(p.parse_args())),indent=2))
