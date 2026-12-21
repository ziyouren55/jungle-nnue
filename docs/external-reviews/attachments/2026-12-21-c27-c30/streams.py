"""C28-C30 v1. Standard library only. No model or scoring dependency."""
import hashlib

def key(*xs):
    return hashlib.sha256('|'.join(map(str, ('J28v1',)+xs)).encode()).hexdigest()

def choose_families(ids):
    ids=list(ids)
    if len(ids)!=4096 or len(set(map(str,ids)))!=4096: raise ValueError('4096 distinct families required')
    return tuple(sorted(ids,key=lambda f:key('dense',f))[:1024]),tuple(sorted(ids,key=lambda f:key('fork',f))[:1024])

def expand(pool,n):
    """pool contains ordered, unique row IDs or actual rows, not slot numbers."""
    if len(pool)<16 or n not in (16,32,64): raise ValueError('bad pool')
    return [pool[i%len(pool)] for i in range(n)]

def assign(main,u,t):
    """u,t are eligible branch rows, child first. Return W,U,T and replacement count."""
    if len(main)!=16:raise ValueError('bad slots')
    k=min(8,len(u),len(t))
    base=list(main)
    return base,base[:16-k]+list(u[:k]),base[:16-k]+list(t[:k]),k

def first_loop(keys):
    """keys[i] = (unmirrored board at ply i, side); earliest detection then shortest period."""
    for h in range(22,len(keys)):
        for p in range(2,25,2):
            a=h-3*p
            if a<16: break
            if keys[h]==keys[h-p] and keys[a:h-p+1]==keys[a+p:h+1]:
                return a,p,h
    return None

def roots(family,seed,keys,eligible):
    """eligible = all exact nonterminal pre-move indices passing the action and clock rules."""
    E=sorted(set(eligible))
    if not E:return dict(U=None,T=None,mode='empty')
    if E[0]<16 or E[-1]>=len(keys)-1:raise ValueError('bad turn')
    u=min(E,key=lambda j:key('uniform',family,seed,j))
    lp=first_loop(keys)
    if lp:
        a,p,h=lp
        pre=[j for j in E if a-8<=j<a]
        pre=sorted(pre,key=lambda j:key('pre',family,seed,j))
        prefer_pre=int(key('mode',family,seed),16)%2==0
        choices=([('pre',pre[0])] if pre else [])+([('repeat',h)] if h in E else [])
        if choices:
            m,t=choices[0 if prefer_pre else -1]
            return dict(U=u,T=t,mode=m,loop=lp)
    return dict(U=u,T=u,mode='uniform_fallback',loop=lp)
