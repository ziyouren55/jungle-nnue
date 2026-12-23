"""Package J31 host evidence only. No model payloads, raw match archives or binaries."""
from study import *
import clockstudy as cs
from pathlib import Path
import json,io,csv,zipfile,tempfile,subprocess,resource
import audit31
from jungle_nnue.engine.rules import _play_legal
REPO=W.parents[4]
DOC=REPO/'docs/experiments/rl-j31-m4'
sys.path.insert(0,str(REPO/'src/jungle_nnue/j30_final'))
import independent
BAG={}
def obj(name,value):
    BAG[name]=json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False).encode()
def csvdata(items):
    fp=io.StringIO(newline='')
    w=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    return fp.getvalue().encode()

def independent_timing():
    totals=Counter()
    data=[]
    jobs=read(W/'timing-plan.json')['jobs']
    require(len(jobs)==72,'timing plan')
    for i,x in enumerate(jobs):
        a=read(W/'blocks'/f'{i:03}.json')
        require(x==a['job'],'timing job order')
        for m,vs in a['runs'].items():
            ts=[r for lane in vs for r in lane['rows']]
            require(len(ts)==24 and sorted(t['i'] for t in ts)==sorted(x['indices']),'timed roots')
            lab='G1-'+str(x['seed'])
            gold=read(MODELS/(lab+'-8192-oracle.json'))['rows']
            for t in ts:
                h=REF['roots'][t['i']]['signatures'][lab]['8192'] if m=='B' else gold[t['i']]['semantic_sha256']
                require(h==t['digest'],'stored signature')
            wall=max(v['stop'] for v in vs)-min(v['start'] for v in vs)
            totals[x['width'],x['seed'],m,x['rep']]+=wall
            data.append(dict(width=x['width'],seed=x['seed'],mode=m,rep=x['rep'],block=x['block'],order=x['order'].index(m),
                     wall=wall,cpu=sum(v['cpu'] for v in vs),nodes=sum(t['nodes'] for t in ts),
                     seconds=sum(t['engine'] for t in ts),to_dict=sum(t['convert'] for t in ts),
                     p95_ms=float(np.percentile([1000*t['elapsed'] for t in ts],95)),signatures=sha(dump(sorted(t['digest'] for t in ts)))))
    timing=read(W/'timing.json')
    for row in timing:
        for mode in MODES:
            require([totals[row['width'],row['seed'],mode,i] for i in range(3)]==row['seconds'][mode],'wall')
    BAG['host/blocks.csv']=csvdata(data)
    require(len(data)==216,'benchmark size')
    return timing

def score(tab,ids):
    # Second implementation of the same family bootstrap, aggregated without color averaging first.
    pts=Counter()
    seeds=Counter()
    pairs=Counter()
    for r in tab:
        val={'W':1,'L':0,'D':.5}[r['result']]
        pts[r['family']]+=val
        seeds[r['seed']]+=val
        pairs[r['family'],r['seed'],r['side']]+=1
    require(len(pairs)==1024 and set(pairs.values())=={1},'cells')
    arr=np.array([pts[k] for k in ids])
    gen=np.random.default_rng(319104)
    means=np.concatenate([arr[gen.integers(0,256,(250,256))].sum(axis=1)/1024 for _ in range(80)])
    a=audit31.summarize(tab,ids)
    require(a['ci']==np.percentile(means,[2.5,97.5]).tolist() and sum(seeds.values())/1024==a['score']
           and a['seed']=={str(k):v/512 for k,v in seeds.items()},'bootstrap cross-check')
    return a

def verify():
    book=freeze()
    independent.OUT=W
    require(sha(Path(independent.__file__).read_bytes())==read(OLD/'independent.json')['inputs']['source'],'verification revision')
    cal=read(W/'calibration.json')
    cfg=read(W/'clock-plan.json')
    require(cfg['code']==sha(Path(cs.__file__).read_bytes()) and cfg['book']==sha(dump(book)),'timing identity')
    require(read(W/'timing-plan.json')['code']==book['code'],'bench identity')
    reserved=set()
    for stage,rows in book['queues'].items():
        for x in rows:
            d=opening(x['seed'])
            keys=[family(pos) for pos in d.positions[9:]]
            require([m.to_list() for m in d.moves]==x['prefix'] and keys==x['keys'] and not reserved.intersection(keys),'queue')
            reserved.update(keys)
    require(sha(b''.join(sorted(bytes.fromhex(k) for k in reserved)))==book['reserved'],'opening keys')
    for t in cal['trials']:
        tag=t['tag']
        plan=cs.binding(book,tag.split('-')[0])
        d=read(W/'stages'/tag/'complete.json')
        require(d['run_id']==plan['run_id'] and d['width']==int(tag.split('-')[1]) and cs.stats(tag)==t,'calibration')
    measured=None
    rows=[]
    checked={}
    more={bytes.fromhex(k) for k in reserved}
    for tag in (['LOCAL-1','clock'] if cal['chosen'] else ['LOCAL-1']):
        plan=bind(book) if tag=='LOCAL-1' else cs.binding(book,'adjusted')
        items,log,meta=independent.layout(plan,book,tag)
        if tag=='clock':require(meta['width']==cal['chosen'],'chosen width')
        with mp.get_context('spawn').Pool(6) as pool:
            receipts=pool.map(independent.verify_game,items,chunksize=4)
        checked[tag]=dict(tasks=len(items),wall=meta['wall'],turns=sum(x['checked'] for x in receipts),
                         bytes=sum(rc['bytes'] for _,_,rc,_ in items),sha=sha(dump(meta)))
        for x in j.records(tag):
            p=initial_position()
            for xy in x['moves']:
                p=_play_legal(p,Move(*xy))
                if p.ply>=9:more.add(bytes.fromhex(family(p)))
            if tag=='clock':
                turns=x['turns']
                for t in turns:
                    require(abs(t['wall']-sum(t[k] for k in ('python_before','native_extra','python_after','to_dict','seconds')))<1e-8 and
                            .07999<=t['budget']<=.1,'time boundary')
                rows.append(dict(family=x['family'],seed=x['seed'],side=x['side'],result=x['result'],end=x['end']['reason'],
                       plies=len(x['moves']),moves_sha=sha(dump(x['moves'])),decisions=len(turns),
                       B_seconds=sum(t['wall'] for t in turns if t['actor']=='B'),
                       LOCAL_seconds=sum(t['wall'] for t in turns if t['actor']=='LOCAL')))
        if tag=='LOCAL-1':
            fresh=read(W/'shadow-new.json')
            require(len(log)==256 and all(x['accepted']==y['accepted'] and x['family']==y['family'] for x,y in zip(log,fresh['rows'],strict=True)),'admission')
        print('verified',tag,len(items),flush=True)
    atomic(W/'extra-for-next.bin',b''.join(sorted(more)))
    checked['extra']=dict(n=len(more),digest=sha((W/'extra-for-next.bin').read_bytes()))
    if cal['chosen']:
        require(cs.stats('clock')==read(W/'clock-time.json'),'actual clocks')
        ids=[r['family'] for r in book['queues']['clock']]
        measured=score(rows,ids)
        BAG['host/clock.csv']=csvdata(rows)
        obj('host/families.json',ids)
    obj('host/independent.json',checked)
    return cal,measured,checked

def render(timing,cal,match,checked):
    doc=[]
    add=doc.append
    diag=read(W/'diag/summary.json')
    a=read(W/'shadow-old.json')['summary']
    b=read(W/'shadow-new.json')['summary']
    add('# J31 主机侧复核与待交接事项')
    add('实验日期　2026-12-24　·　WSL2　·　PT-Terra-H512 G1-2521 与 G1-2522')
    add('**WSL 启动包核验通过，Mac 真机尚待回执。** 启动包由本地真实文件构建，私有权重不在本报告包内。'
        '已登记 64 个试产族，尚无 Mac 端对局回收、训练入库或长期投产。正式 H0 和对弈默认值不变。')
    add('## 一　交接边界')
    add('主机 AVX2 与强制标量各 312 根，8 组双视角首层原始和与 12 次诊断搜索全部通过。'
        '四盘校验局共 1,055 次决策，按非计时字段与原谱一致并完成独立规则复演。'
        '实际交付 ZIP 在临时空目录、隔离 Python 中重新编译，两个模型各过一个根，清单 37 个文件，队列 64 族。'
        '登记事务重复运行新增 0 族，异批同号与重复键回滚测试通过。Mac 并发、暂停恢复、冲突返回、实际有效吞吐与内存峰值均未实测。')
    add('## 二　同机三路径')
    lines=['|进程|权重|LOCAL 对 B 三轮倍率|中位数|LOCAL 对 FULL 中位数|','|---:|---|---|---:|---:|']
    for x in timing:
        ratio=' / '.join(f'{q:.3f}' for q in x['ratios']['B'])
        lines.append(f"|{x['width']}|G1-{x['seed']}|{ratio}|{x['median']['B']:.4f}|{x['median']['FULL']:.4f}|")
    add('\n'.join(lines))
    add('两个模型、两个并发、三轮、每轮 144 根、三条路径，合计 5,184 次搜索。同步墙钟和 CPU 秒分开保存，逐根验签均通过。'
        '时间仅限这台 WSL 主机。另对真实开局、中盘和后段轨迹第 18、90、180 半步，每线各取前 16 个可用局面。')
    add('## 三　瓶颈和一次受控改动')
    add(f"互斥计时版相对未插桩版耗时增加 {diag['overhead']:.2%}。计时器进入子阶段时停止父阶段计时，下表以诊断版的计时总和为分母。"
        '计时本身会改变小函数的相对占比。首层反量化、偏置、激活和乘积在一个 SIMD 循环内，合并测量。')
    sh=diag['shares']
    groups=[('根初始化',['construction']),('走法生成',['moves']),('排序',['order']),('置换表查找与写回',['probe','store']),
            ('走子、撤销和栈操作',['make_unmake']),('其余搜索',['search_other']),('搜索对象析构',['destruction']),
            ('镜像与变化格',['mirror_changes']),('局部关系',['relations']),('刷新',['refresh']),('正向／逆向更新',['forward','reverse']),
            ('累加器复制',['copy']),('反量化至乘积',['front']),('上下文',['context']),('FC0 及激活',['fc0']),
            ('FC1 及激活、组装',['fc1']),('FC2 和跳连',['fc2']),('概率归一化',['softmax']),('其余评价',['acc_other'])]
    add('\n'.join(['|阶段|占比|','|---|---:|']+[f"|{name}|{sum(sh[k] for k in keys):.2%}|" for name,keys in groups]))
    e=diag['events']
    add(f"两轮累计复制 {e['copy_bytes']:,} 字节，刷新 {e['full_rows']:,} 行，增量 {e['delta_rows']:,} 行。"
        f"三个全连接阶段合计 {diag['fc_share']:.2%}，理想加倍时整体验算为 {diag['ideal_double_fc']:.3f} 倍。"
        '复制与增量更新的合计占比对应的理想加倍收益低于 5%，本次集中验证开销更高的全连接部分。')
    if 'fc_ratio' in diag:
        add(f"仅在私有副本把独立输出的 SIMD 分块从 16 扩大到 32，不改变每路列求和顺序。"
            f"312 个历史根和 96 个实战根逐根复现，每组四轮交替测得合计 {diag['fc_ratio']:.4f} 倍。"
            '该对照为单核独立程序整批墙钟，含启动、权重加载和结果输出。未跨机器复核，未切换 Mac 版本或用于等时复验。')
    add('## 四　受保护局面冲突')
    lines=['|样本|完整候选族|接纳|涉及保护冲突|实搜半步|串行可省时间上限|','|---|---:|---:|---:|---:|---:|']
    for title,x in [('J30 原批',a),('独立批',b)]:
        lines.append(f"|{title}|256|{x['accepted']}|{x['protected']}|{x['steps']:,}|{x['max_fraction']:.2%}|")
    add('\n'.join(lines))
    dur=checked['LOCAL-1']['wall']
    add(f"独立批耗时 {dur:.2f} 秒，每小时共同接纳 {3600*b['accepted']/dur:.1f} 族，每线折算 {57600*b['accepted']/dur:.1f} 行。"
        '包含筛选、写回、读回及准入。运行时另有一次短暂的项目回归测试，计时仅供参考。此批为验证数据，不入训练池。')
    add('主机按实际完整棋谱逐手预警，两批的拒绝原因、保护冲突、候选序列、16 个抽样位置、双线接纳和后续去重状态均与原逻辑一致。'
        '模拟仅依赖当前及以前的局面，余量、可选走法数量和第一次合格出现均在当时确定。首评拒绝单独处理，后续碰撞无法推翻已确认的保护冲突，拒绝族不改变去重集。'
        '串行上限以两线的累计单步调用秒数为分母，未扣在线判断和并发影响。未实际截断对局，未验证有效产能净增至少 5%，不能启用早停。')
    add('## 五　调用时限复核')
    lines=['|方式|并发|B 外层 P95 毫秒|LOCAL 外层 P95 毫秒|均值差毫秒|满足近似等时|','|---|---:|---:|---:|---:|---|']
    for x in cal['trials']:
        m=x['modes']
        typ,width=x['tag'].split('-')
        lines.append(f"|{'原时限' if typ=='reference' else '补偿'}|{width}|{m['B']['wall']['p95']:.2f}|{m['LOCAL']['wall']['p95']:.2f}|{x['delta_ms']:+.2f}|{'是' if x['valid'] else '否'}|")
    add('\n'.join(lines))
    if match:
        x=read(W/'clock-time.json')
        w,d,l=match['WDL']
        add(f"选定 {cal['chosen']} 路，独立 256 族两线换色共 1,024 盘，无剔除。LOCAL {w} 胜 {d} 和 {l} 负，"
            f"得分率 **{match['score']:.2%}**，整族 20,000 次重采样的 95% 区间 [{match['ci'][0]:.2%}, {match['ci'][1]:.2%}]。"
            f"2521 和 2522 两线分别为 {match['seed']['2521']:.2%}、{match['seed']['2522']:.2%}。"
            f"共复演 {checked['clock']['turns']:,} 次决策，核对视角、终局、任务身份和摘要。")
        lines=['|路径|平均毫秒|P50|P95|P99|超过 100 ms|超过 110 ms|平均节点|平均深度|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for mode,m in x['modes'].items():
            t=m['wall']
            lines.append(f"|{mode}|{t['mean']:.2f}|{t['p50']:.2f}|{t['p95']:.2f}|{t['p99']:.2f}|{m['over100']:,} ({m['over100']/m['n']:.2%})|{m['over110']:,}|{m['nodes']:,.0f}|{m['depth']:.2f}|")
        add('\n'.join(lines))
        q='符合预设近似等时条件' if x['valid'] else '时间指标发生漂移，无法确认整次调用等时'
        interp='按族区间覆盖 50%，无法确认得分有提升。' if match['ci'][0]<=.5<=match['ci'][1] else ('按族区间整体高于 50%，有正向信号。' if match['ci'][0]>.5 else '按族区间整体低于 50%，出现反向信号。')
        add(f"全赛 LOCAL 减 B 的外层时间均值差为 {x['delta_ms']:+.3f} ms，{q}。{interp}"
            '保留到时前最后完成层。时间控制只读取外层与引擎耗时差，不根据赛果调整。分位指标不保证每一手小于 100 ms。'
            'Python 调用前、原生计时外、返回及字典转换分别见 host/clock-time.json。')
    else:add('无并发档满足校准条件，未开正式直赛。')
    add('## 六　复查与后续')
    add('解压主机研究包后运行 python3 -B audit31.py，需 NumPy。摘要、未提前中止的两批筛选统计和主赛区间可重算。'
        '原始大文件与主机保护键只存于实验目录。后续发批在完整增量保护集内加入 research/extra-for-next.bin，维持本批试产身份和隔离边界。')
    add('M4 验证因设备回执暂缺。Mac 端先读启动包内的 MAC.md，回传 M4-return.zip 后再核对原始记录、首批前八族、版本、重启恢复和任务冲突。'
        'WSL 研究不能替代 Mac 真机验收。')
    return ('\n\n'.join(doc)+'\n').encode()

def main():
    timing=independent_timing()
    cal,match,checked=verify()
    for k in ['timing.json','timing-plan.json','pilot-binding.json','clock-plan.json','calibration.json','diag/summary.json',
              'diag/sample.json','shadow-new.json','shadow-old.json']:
        BAG['host/'+k]=(W/k).read_bytes()
    if match:BAG['host/clock-time.json']=(W/'clock-time.json').read_bytes()
    for x in ['host/release.json','issue/detached-check.json','dispatch-check.json','host/host-avx2/differences.json',
              'host/host-scalar/differences.json','host/host-scalar/pass.json','reject-opportunity.json']:
        BAG['handoff/'+x]=(HOST/x).read_bytes()
    BAG['handoff/preflight.json']=next(HOST.glob('preflight-*.json')).read_bytes()
    for k in ['plan.md','handoff.md']:
        BAG['protocol/'+k]=(DOC/k).read_bytes()
    for f in sorted((REPO/'scripts/j31').glob('*.py')):
        if (W/'runtime'/f.name).is_file():require((W/'runtime'/f.name).read_bytes()==f.read_bytes(),'runtime changed')
        BAG['source/scripts/j31/'+f.name]=f.read_bytes()
    for k in ['j31_wsl.sh','j31_follow.sh']:
        BAG['source/scripts/'+k]=(REPO/'scripts'/k).read_bytes()
    kit=dispatch.KIT
    for line in (kit/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha((kit/name).read_bytes())==h,'kit copy')
        BAG['source/kit/'+name]=(kit/name).read_bytes()
    BAG['source/kit/SHA256SUMS']=(kit/'SHA256SUMS').read_bytes()
    BAG['source/independent.py']=Path(independent.__file__).read_bytes()
    BAG['audit31.py']=Path(audit31.__file__).read_bytes()
    report=render(timing,cal,match,checked)
    BAG['00-RESULTS.md']=report
    obj('summary.json',dict(match=match,calibration=cal['chosen'],host_qualified=True,m4_return='pending',
                            production=False,training=False,queue='310401',revision=PLAN['revision']))
    require(not any(k.endswith(('.so','.pt','.u32','.i16le','.f64le','.bin','.zip','.sqlite3')) for k in BAG),'unexpected payload')
    BAG['SHA256SUMS']=''.join(sha(BAG[k])+'  '+k+'\n' for k in sorted(BAG)).encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for name,data in sorted(BAG.items()):
            z.writestr(zipfile.ZipInfo(name,date_time=(2026,12,24,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as z:
            require(z.testzip() is None and len(z.namelist())==len(BAG),'ZIP CRC')
            z.extractall(tmp)
        subprocess.run([sys.executable,'-I','-B','audit31.py'],cwd=tmp,check=True)
    target=HOST/'J31-WSL-review-20261224.zip'
    atomic(target,stream.getvalue())
    atomic(DOC/'results.md',report)
    atomic(W/'review.json',dump(dict(sha256=sha(target.read_bytes()),size=target.stat().st_size,
                                     members=len(BAG),match=match,checked=checked)))
    status('host_complete',receipt='pending')
if __name__=='__main__':main()
