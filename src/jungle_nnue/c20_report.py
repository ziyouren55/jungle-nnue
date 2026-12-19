"""Build a read-only snapshot of completed C20 branch records and verify the archive."""
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
from .c20_history import (OUT, FIX, f, Game, Move, read, save, sheet, position_hash,
                          act, require, segments, legal_moves, TRAPS)
from .c20_metrics import calculate, load, outcomes
from .c20_final_metrics import analyze


def summarize():
    records=[]
    by={}
    for file in sorted((OUT/'branches').glob('*.json')):
        r=read(file)
        row=r['row']
        gid=row['game_id']
        by[gid,r['arm']]=r
        game=Game.replay(r['log'])
        i=row['k']-1
        require(position_hash(game.positions[i])==row['hash'],'wrong root')
        actions=[t['move'] for t in r['turns'] if t['move']]
        require([m.to_list() for m in game.moves[i:]]==actions,'move history')
        result=r['log']['result']
        records.append(dict(game_id=gid,tier=row['tier'],family=row['family'],label=row['label'],
                            k=i+1,side=row['side'],arm=r['arm'],N=r['N'],first=act(game.positions[i],game.moves[i]),
                            result=result['winner']*row['side'] if result else None,
                            reason=result['reason'] if result else r['status'],steps=len(actions),seconds=r['elapsed'],
                            loops=sum(a>=i for a,b in segments(game.positions))))
    sheet('branches',records)
    stats=calculate(OUT)
    for k in ('attack','changes','signals'):
        sheet(k,stats[k])
    save('summary.json',stats)
    lines=[]
    diffs=[]
    complete=0
    for row in read(OUT/'roots.json'):
        gid=row['game_id']
        arms={a:by[gid,a] for a in 'ABCDORX' if (gid,a) in by}
        if not arms:
            continue
        complete+=int(all(a in arms and arms[a]['status']=='terminal' for a in 'ABCD'))
        def result(a):
            if a not in arms:
                return '待跑'
            y=arms[a]['log']['result']
            return '未完' if not y else {1:'胜',0:'和',-1:'负'}[y['winner']*row['side']]
        diff=''
        for x,y in [('A','R'),('C','D')]:
            if x in arms and y in arms:
                for j,(a,b) in enumerate(zip(arms[x]['turns'],arms[y]['turns']),row['k']):
                    if a['move']!=b['move']:
                        p=Game.replay(arms[x]['log']).positions[j-1]
                        fmt=lambda t:act(p,Move(*t['move'])) if t['move'] else '认输'
                        text=f"{j} {'我' if p.side==row['side'] else '对'} {fmt(a)} / {fmt(b)}"
                        if y=='D':
                            diff=text
                        diffs.append(dict(game_id=gid,pair=x+y,first=text))
                        break
        lines.append('|'+ '|'.join([gid,str(row['k']),row['label'],*map(result,'ABCD'),diff])+'|')
    if diffs:
        sheet('differences',diffs)
    table=[]
    for x in stats['attack']:
        if x['model']!='all' or x['families'] not in (8,16,32):
            continue
        table.append('|'+ '|'.join(map(str,[x['tier'],x['families'],'我' if x['attack']=='1' else '对',
            x['games'],x['contact_games'],x['entries_games'],x['entries'],
            *[str(x[tag+'_den4'])+'/'+str(x[tag]) for tag in ('g0','g1','g2','same','switch')]]))+'|')
    signal=[]
    for x in stats['signals']:
        if x['side']=='-1':
            signal.append(f"|{x['tier']}|{x['possible']}|{x['candidates']}|{x['played']}|{x['converted']}|")
    transitions=[]
    for r in stats['changes']:
        if r['group'] in ('fixed','system'):
            transitions.append('|'+ '|'.join(map(str,r.values()))+'|')
    risk=load(OUT,'risk')
    singles=[x for x in risk if x['guards']=='1']
    threat=[x for x in singles if x['unguarded']=='True']
    require(len(singles)==253 and len(threat)==93 and all(
        (x['forced4']=='1')==(x['unguarded']=='True') for x in singles),'risk totals')
    attack_wld=[x for x in threat if float(x['win'])<.5]
    pair_lines=[]
    for label in ('fixed','system'):
        ok=[r for r in records if r['arm']=='A' and r['result']==0 and
            (r['label']=='fixed')==(label=='fixed')]
        def paired(a):
            vals=[r['result'] for r in records if r['arm']==a and r['result'] is not None and
                  any(z['game_id']==r['game_id'] for z in ok)]
            return outcomes(vals)
        pair_lines.append(f"|{label}|{len(ok)}|{paired('B')}|{paired('C')}|{paired('D')}|")
    overview=''
    if complete==38:
        for name,rows in analyze(OUT).items():
            sheet(name,rows)
        overview=(f.ROOT/'docs/experiments/rl-c20/overview.md').read_text().split('## 决策摘要')[-1]
    report=f"""# C20 兽穴攻防和同根续局

2026-12-19 · 开发集 · 本次快照完成 {complete}/38 个完整四组，附加重跑不增加样本。正式模型 PT-Terra-H512 H0 保持不变。

{'## 决策摘要' if overview else ''}{overview}

## 逐项证据

1. 同开局 16 族各 128 盘，D10 和 T100 各有 112、113 盘接近我穴，实际进入陷阱 111、80 盘。面对一名可吃守卫，进入后四手内同方入穴为 42/50 与 15/49。样本含同局多次事件，两个对手搜索协议与耗时不同。D10 选子和落点各 10 访问，T100 每手最多 100 毫秒与 20 万节点。不能仅凭比例给出同预算强弱归因。
2. D10-010 第 110 手狮 c8 到 d8，我方第 111 手从 e8 吃入 d8，对虎 f9 吃进 e9，114 手入 d9。第 107 手我方根分已经降至 −9992。D10-097 第 67 手狮 c2 进入无人可吃的 c1，第 69 手入 d1。两例的主根即使教师接管也输。D10-075 原谱无吃子和，按节点重跑学生败，教师接管守和。旧配时原谱不可替代 A。末段证据见 cases 和 proof.csv。在实战着界内强制败而另有走法能排除同界威胁的检验中，检出窗口数为 {stats['totals']['windows']}。界内未胜不能证明能保和。
3. 四组逐局和配对矩阵见下。T100-212 首着加深与教师同选狮 e7 到 d7，学生续走均和，接管胜。第 113 手学生调狗 f8 到 e8，教师调虎 b8 到 b7。指定首着等深 6 的学生根方分数为狗 +0.927、虎 +0.693。单条实战不能证明狗着必和，也不能证明虎着必胜。T100-055 学生加深与教师一步都未救回，教师接管胜。
4. T100-120 第 333 手实战狮吃狗强制重走负，A/B 狼 a8 到 a7 和，C/D 狼 a8 到 b8 胜。上述非吃子线路在第 337 手出现吃子重置，胜和都不能归因于简单熬过六手。15 个候选中没有能保证六手内已终局且不败的走法，五个候选允许对手在界内强制胜。proof/333.json 列出反例线。未证明长期最优防守。
5. 正式输入为 1008 位置、2676 关系及 17 上下文。鼠猫 A 两向互反在同视角合并，两个视角的偏移后 ID 为 1186、1371。B 和 C 仅保留猫吃鼠，分别为 2679/1363 和 2683/1361。D/E 无该对关系。20 个合成变体和 32 个实盘输入逐一比对四套网络，ID 和上下文一致，WLD 误差不超过 1e-12。未发现该路径实现错误，不代表估值正确。
6. 单次决策和整条线路之间的差距支持在新的开发开局上检验多步采样。现有特征误差不直接证明应加新输入。

## 攻防表

族数对应共同开局前缀，各行按攻方计。守卫列为进入后四半步内入穴事件数 / 该组进入事件数。统计同格和换入口时以防守方吃去第一子为前提。8 族三档可比，16 族 D10 和 T100 可比，32 族只有 T100。

|档|族|攻方|盘|接触盘|进入盘|进入次|零守卫|一守卫|多守卫|同格接替|换入口|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

## 单守卫的后续风险

按合法着枚举。若守卫吃掉进攻子后仍有同格回吃或切换入口的合法着，标记为 1。这里只列对方进攻，未要求守方必须吃。候选数含大量重复局面。D10、T100 的选择分布可能不同，不能以此直接判定神经网络缺陷。

|对手|可接替|候选|实际走出|四手内入穴|
|---|---:|---:|---:|---:|
{chr(10).join(signal)}

### 从能接替到能兑现

共 617 次实际进入，15 次落子即终局不再取静态特征，余 602 次逐一按攻方为目标核查四手内能否强制入穴。双方合计 253 次单守卫进入中，93 次在唯一守卫吃子后能接替至无人能吃的入口，全部通过强制入穴验证。另 160 次未通过，包括有机会换入口但仍有新守卫的 3 次。这是短程战术结构与实战选样共同产生的结果，重复事件相关，不能把 93/93 外推到其他棋形。两名守卫时需分别看每个回复，不能把不同回复下的机会合并。

- T100-193 第 77 手虎进 c1，狮吃虎后鼠转 d2，狼仍能吃鼠。T100-012 第 258 手狮吃进 c9 后被象吃，豹可换 d8 但那里仍有狗，实战先动猫，稍后进 d8 的豹也被吃。D10-031 第 132 手则是我方虎被吃，备用 c9 仍有人守。
- 93 次已证强制入穴时，原学生静态网络给攻方胜概率低于 0.5 的有 {len(attack_wld)} 次，涉及 {len(set(x['family'] for x in load(OUT,'games') if any(y['game_id']==x['game_id'] for y in attack_wld)))} 个开局族。此时还轮到守方，W/L 已翻回攻方。不能把终局附近的错误等同于更早的败因。
- 位置统计可在当前状态离线提取。压力表枚举 83,807 个位置的候选花费约 5.02 秒，不包含网络与搜索，不能当作引擎每秒节点数。当前模型已有部分识别能力，暂不改特征表。

### A 重跑和棋子集

下列为学生视角的胜/和/负，未完成的分支不计。固定案例与系统抽样分开读。

|类别|A 和棋盘数|首着加深 B|教师一步 C|连续接管 D|
|---|---:|---|---|---|
{chr(10).join(pair_lines)}

## 局面配对

O 为历史，A 为节点基线，B 只把首着加到 4 倍，C 只用教师首着，D 用同一首着后持续接管。W/D/L 表示我方胜和负，第一字母为原组，第二字母为对照后。按实际成对完成计算，故各行分母可能不同。

|样本|配对|盘|族|WW|WD|WL|DW|DD|DL|LW|LD|LL|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(transitions)}

|局号|起手|分层|A|B|C|D|C/D 首处分歧|
|---|---:|---|---|---|---|---|---|
{chr(10).join(lines)}

## 边界

每步保存首选和完成深度，部署 ABI 没有兄弟节点完整排序或全部上下界，不能据此声称某着被剪枝。等深表从实际走子后的子节点冷启动，深度标签含第一手，终局与普通 WLD 分开。分支按固定节点，旧谱按配时。一次分支只支持该次应答。T100 共用首着也可能因对方时钟产生分歧。附录复评使用另一个独立会话，部分与 T100 续局同时运行。因开局族和局面定向筛选，不把矩阵解释为整体棋力。未完成项与无分歧项均可在 branches.csv 和 roots.csv 核查。"""
    (OUT/'results.md').write_text(report+'\n')
    return stats,complete

def cases():
    for gid in [*FIX,'D10-010','D10-097','D10-075']:
        data=read(OUT/'games'/(gid+'.json'))
        game=Game.replay(data['log'])
        rows=['# '+gid+' 原始局面复盘','','2026-12-19','',
              '手号按原谱，计数取走前，根分只列学生，守卫数按攻方进入对方陷阱后合法吃子来源统计。','',
              '|手|行棋|走法|已走|无吃子|守卫|学生根分|','|---:|---|---|---:|---:|---:|---:|']
        for i,m in enumerate(game.moves[16:],16):
            p,q=game.positions[i:i+2]
            actor,value,*_=data['turns'][i-16]
            guards=sum(r.target==m.target for r in legal_moves(q)) if m.target in TRAPS[-p.side] else ''
            rows.append(f"|{i+1}|{actor}|{act(p,m)}|{p.ply}|{p.no_capture}|{guards}|{'' if value is None else round(value,4)}|")
        folder=OUT/'cases'
        folder.mkdir(exist_ok=True)
        (folder/(gid+'.md')).write_text('\n'.join(rows)+'\n')


def raw_probes():
    evidence={}
    for folder in sorted((OUT/'logs').glob('*')):
        if not folder.is_dir() or folder.name.startswith('D10'):
            continue
        with (folder/'responses.jsonl').open() as responses,(folder/'requests.jsonl').open() as requests:
            for req,ans in zip(requests,responses):
                if not ans.endswith('\n'):
                    continue
                request=json.loads(req)
                key=request['id']
                if not key.startswith(('root-','extra-','role-')):
                    continue
                answer=json.loads(ans)
                require(answer['id']==key,'raw response')
                if key.startswith('root-'):
                    gid=key[5:]
                    path=OUT/'probes'/(gid+'.json')
                    if not path.exists():
                        continue
                    probe=read(path)
                    root=Game(f.Position.from_dict(request['initial']))
                    for m in request['moves']:
                        root.push(Move(*m))
                    require(position_hash(root.position)==probe['row']['hash'] and
                            probe['T']['move']==answer['chosen_move'],'teacher prefix')
                evidence[key]=dict(request=request,answer=answer)
    return evidence


def pack():
    stats,count=summarize()
    cases()
    files={}
    for pat in ('*.csv','manifest.json','budget.json','freeze.json','summary.json','clock.json','results.md',
                'features/*.json','cases/*.md','cases/*.json','proof/*.json','extra/*.json','divergences/*.json','probes/*.json'):
        for path in OUT.glob(pat):
            files[str(path.relative_to(OUT))]=path.read_bytes()
    for row in load(OUT,'branches'):
        name=row['game_id']+'-'+row['arm']+'.json'
        files['branches/'+name]=(OUT/'branches'/name).read_bytes()
    for path in (OUT/'games').glob('*.json'):
        folder='d10_games' if path.name.startswith('D10') else 'cases'
        files[folder+'/'+path.name]=path.read_bytes()
    for path in Path(__file__).parent.glob('c20_*.py'):
        files['scripts/'+path.name]=path.read_bytes()
    for name in ('engine/native/c20_bound.cpp','src/jungle_nnue/captures.py',
                 'src/jungle_nnue/pikafish_transfer/geometry.py','src/jungle_nnue/pikafish_transfer/relations_v3.py'):
        files['scripts/'+Path(name).name]=(f.ROOT/name).read_bytes()
    files['scripts/test_c20.py']=(f.ROOT/'tests/test_c20.py').read_bytes()
    files['README.md']=(f.ROOT/'docs/experiments/rl-c20/README.md').read_bytes()
    files['probes.jsonl']=''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in raw_probes().values()).encode()
    files['checksums.sha256']=''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n' for k,b in sorted(files.items())).encode()
    dest=OUT/('C20-AI-lite-'+OUT.name+'.zip')
    temp=dest.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,b in files.items():
            archive.writestr(name,b)
    with tempfile.TemporaryDirectory(dir=OUT) as d,zipfile.ZipFile(temp) as archive:
        require(archive.testzip() is None,'crc')
        archive.extractall(d)
        root=Path(d)
        require(all((root/n).read_bytes()==b for n,b in files.items()),'archive content')
        require(calculate(root)==stats,'metrics')
        if count==38:
            require(analyze(root)==analyze(OUT),'final metrics')
            require(len(list((root/'cases').glob('second-*.json')))==64,'second coverage')
            require(len(list((root/'cases').glob('follow-*.json')))==10,'supplement coverage')
            for row in load(root,'second'):
                name='second-{game_id}-{k}-{arm}-{rep}.json'.format(**row)
                case=read(root/'cases'/name)
                require(case['log']['result']['winner']*int(row['side'])==int(row['result']),'second score')
                source=read(root/'branches'/('%s-%s.json'%(row['game_id'],row['arm'])))
                k=int(row['k'])
                require(source['log']['moves'][:k]==case['log']['moves'][:k],'second prefix')
            for row in load(root,'branches'):
                record=read(root/'branches'/('%s-%s.json'%(row['game_id'],row['arm'])))
                end=record['log']['result']
                require((end is None and not row['result']) or (end and
                        end['winner']*int(row['side'])==int(row['result'])),'branch score')
        require(len(list((root/'d10_games').glob('*.json')))==128,'D10 evidence')
        for path in [*(root/'branches').glob('*.json'),*(root/'d10_games').glob('*.json'),*(root/'cases').glob('*.json')]:
            data=read(path)
            game=Game.replay(data['log'])
            if 'row' in data:
                row=data['row']
                require(position_hash(game.positions[row['k']-1])==row['hash'],'prefix')
    temp.replace(dest)
    save('archive.json',dict(zip=dest.name,sha256=f.sha256_file(dest),bytes=dest.stat().st_size,
        verified=True,complete=count,branches=stats['totals']['branches'],files=len(files)))
    if (OUT/'finished.json').exists():
        save('finished.json',dict(complete=count,requested=38,status='complete' if count==38 else 'partial',
                                  archive=read(OUT/'archive.json')))
    print('verified',dest,count,stats['totals'])


if __name__=='__main__':
    pack()
