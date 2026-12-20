"""C23-v1. Standard-library check for one fixed two-seed, colour-swapped match.
Run python paired_score.py games.csv R4-R3 M --families main_families.txt
CSV: pair,seed,family,side,result. side = left player's +1/-1, result = left W/D/L.
Pass the games of one search budget only. The family file is in frozen order.
"""
import csv, json, random, argparse, statistics
from pathlib import Path
C = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def summarize(rows, pair, families, repeats):
    seeds = C["seeds"]
    matches = {}
    allowed = set(families)
    require(allowed and len(allowed) == len(families), "empty or duplicate opening family")
    for r in rows:
        if r["pair"] != pair:
            continue
        key = r["family"], int(r["seed"]), int(r["side"])
        f, seed, side = key
        require(f in allowed and seed in seeds and side in (-1,1), f"unplanned row {key}")
        require(key not in matches and r["result"] in ("W","D","L"), f"duplicate or invalid {key}")
        matches[key] = {"W":1.0,"D":0.5,"L":0.0}[r["result"]]
    require(len(matches) == len(families)*2*len(seeds), "incomplete paired match")
    rates = {s:statistics.mean(v for (_,k,_),v in matches.items() if k==s) for s in seeds}
    ys = [statistics.mean(matches[f,s,t] for s in seeds for t in (-1,1)) for f in families]
    rng = random.Random(C["bootstrap_seed"])
    boot = sorted(sum(rng.choices(ys,k=len(ys)))/len(ys) for _ in range(repeats))
    def quant(p):
        x=(len(boot)-1)*p
        i=int(x)
        return boot[i]+(x-i)*(boot[min(i+1,len(boot)-1)]-boot[i])
    wdl = [sum(v==j for v in matches.values()) for j in (1,.5,0)]
    return dict(pair=pair,families=len(ys),games=len(matches),W_D_L=wdl,
                score=statistics.mean(ys),per_seed=rates,ci95=[quant(.025),quant(.975)])

def selftest():
    rows=[dict(pair="R4-R3",family=f,seed=s,side=t,result=v)
          for f,v in zip("abcd","WWDL") for s in C["seeds"] for t in (-1,1)]
    a=summarize(rows,"R4-R3",list("abcd"),100)
    require(a["score"]==.625 and a["W_D_L"]==[8,4,4],"scoring")
    for bad in (rows[1:],rows+[rows[0]],[dict(rows[0],result="X")]+rows[1:]):
        try:
            summarize(bad,"R4-R3",list("abcd"),100)
        except ValueError:
            continue
        raise AssertionError("bad data accepted")
    print("PASS")

if __name__ == "__main__":
    import sys
    if sys.argv[1:]==["--selftest"]:
        selftest()
    else:
        p=argparse.ArgumentParser()
        p.add_argument("csv")
        p.add_argument("pair",choices=C["must_play"]+C["secondary"])
        p.add_argument("profile",choices=["L","M","S","standard"])
        p.add_argument("--families",required=True)
        args=p.parse_args()
        n={a["id"]:a["match"] for a in C["profiles"]}
        n["standard"]=C["standard_eval_families"]
        fs=Path(args.families).read_text(encoding="utf-8-sig").splitlines()
        require(len(fs)==n[args.profile] and all(x.strip()==x and x for x in fs),"wrong family list")
        with open(args.csv,encoding="utf-8-sig",newline="") as fp:
            print(json.dumps(summarize(csv.DictReader(fp),args.pair,fs,C["bootstrap_count"]),indent=2))
