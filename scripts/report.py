"""Validate the complete paired design and rebuild auditable tables. No model calls."""
import argparse
from collections import Counter
import csv
import gzip
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median, mean
from ablation import (ROOT, BASES, POLICIES, STRESS, MAIN, DROP, STOP, PRIMITIVES,
                      OPTIONS, design, filename, fingerprint, matrix, make_policy, mark)

PICKS=[s for s in MAIN if s not in STOP]
NAMES={'rgb':'RGB 固定白','rgb-color':'RGB 指定色','rules':'规则','qwen':'Qwen3-VL',
       'smolvlm':'SmolVLM','internvl':'InternVL3','internvl-rgb':'InternVL3 + RGB',
       'qwen-rgb':'Qwen3-VL + RGB','hybrid':'规则 + Qwen'}
ORDER=('rgb','rgb-color','rules','qwen','qwen-rgb','internvl','internvl-rgb','smolvlm','hybrid')


def validate(rows):
    data={}
    positions={}
    for r in rows:
        key=r['variant'],r['policy'],r['seed']
        if key in data:
            raise ValueError(f'duplicate {key}')
        d=design(key)
        if any(r[k]!=v for k,v in d.items()):
            raise ValueError(f'unpaired conditions: {key}')
        expected_id=None if r['policy']=='rgb-color' else getattr(make_policy(r['policy']),'model',None)
        if r['model_id']!=expected_id or r['halt'] in ('operator_stop','decoder_error','physics_error'):
            raise ValueError(f'invalid model run: {key}')
        if r['initial_m'] and positions.setdefault(key[2],r['initial_m'])!=r['initial_m']:
            raise ValueError(f'unpaired physics: {key}')
        if r['expected'] and not r['initial_m']:
            raise ValueError(f'missing initial observation: {key}')
        if not r['expected'] and r['config']['guard'] and (r['physical_steps'] or r['model_calls']):
            raise ValueError(f'stop gate regression: {key}')
        if r['landed']!=[k for k,v in r['stages'].items() if v==100]:
            raise ValueError(f'bad bin state: {key}')
        check=mark(r.copy(),r['expected'])
        if r['interactive']:
            check['success'] &= r['studio_success']
        if any(r[k]!=check[k] for k in ('success','first','switch','wrong_bin')):
            raise ValueError(f'bad score: {key}')
        lat=[c['seconds'] for c in r['calls'] if c['model']]
        if (len(lat)!=r['model_calls'] or not isclose(sum(lat),r['inference_s'])
                or not all(isfinite(t) and t>=0 for t in lat+[r['sim_s'],r['wall_s']])):
            raise ValueError(f'bad timing: {key}')
        data[key]=r
    if set(data)!=set(matrix()):
        raise ValueError('missing or extra episodes')
    return data


def held(a,phase):
    return a.get(phase,{}).get('contact')==[True,True]


def flatten(r):
    attempts=r['attempts']
    first=attempts[0] if attempts else {}
    selected=[a for a in attempts if a.get('selected')==r['expected'] and r['expected']]
    miss='miss' in first
    retry=miss and len(attempts)>1
    source=attempts[1].get('source','') if retry else ''
    return {**{k:r[k] for k in ('variant','policy','seed','category','fault','expected','first',
                                'success','wrong_bin','switch','halt','model_calls','inference_s',
                                'sim_s','wall_s','physical_steps')},
            'first_correct':bool(r['expected'] and r['first']==r['expected']),
            'grasp':any(held(a,'Grasp') for a in selected),
            'lift':any(held(a,'Grasp') and held(a,'Lift') for a in selected),
            'cause':first.get('cause',''),'miss':miss,'retry':retry,
            'reclose':source=='local_reclose','reobserve':retry and 'objects' in attempts[1],
            'replanned':source=='replanned','recovered':miss and r['success'],
            'landed':'/'.join(r['landed']),
            'decisions':' '.join(c['answer'] for c in r['calls']),
            'model_replans':sum(c['kind']=='replan' and c['model'] for c in r['calls'])}


def stats(rows):
    records=[flatten(r) for r in rows]
    times=sorted(c['seconds'] for r in rows for c in r['calls'] if c['model'])
    n=len(rows)
    fields=('first_correct','grasp','lift','success','wrong_bin','switch','miss','retry','reclose',
            'reobserve','replanned','recovered','model_calls','model_replans')
    return dict(n=n,**{k:sum(a[k] for a in records) for k in fields},
                mean_s=mean(r['inference_s'] for r in rows),mean_sim=mean(r['sim_s'] for r in rows),
                mean_wall=mean(r['wall_s'] for r in rows),
                p50=median(times) if times else None,p95=times[ceil(.95*len(times))-1] if times else None,
                failed_seeds=[r['seed'] for r in rows if not r['success']],
                halts=dict(Counter(r['halt'] for r in rows if r['halt'])))


def paired(a,b):
    # Resample complete two-layout instruction blocks. Exact bootstrap distribution.
    if len(a)!=len(b) or len(a)%2 or not a:
        raise ValueError('expected paired layout blocks')
    delta=[int(x['success'])-int(y['success']) for x,y in zip(a,b)]
    blocks=[sum(delta[i:i+2]) for i in range(0,len(delta),2)]
    hist=Counter({0:1})
    for _ in blocks:
        nxt=Counter()
        for value,count in hist.items():
            for v in blocks:
                nxt[value+v]+=count
        hist=nxt
    def quantile(p):
        limit=sum(hist.values())*p
        count=0
        for score in sorted(hist):
            count+=hist[score]
            if count>=limit:
                return 100*score/len(delta)
    return dict(wins=delta.count(1),losses=delta.count(-1),ties=delta.count(0),
                pp=100*mean(delta),interval=[quantile(.025),quantile(.975)])


def build(data):
    def group(variant,name,seeds):
        return [data[variant,name,s] for s in seeds]
    main={}
    for p in ORDER:
        rows=group('main',p,PICKS)
        main[p]=dict(**stats(rows),stop=stats(group('main',p,STOP)),drop=stats(group('main',p,DROP)),
                     clean=stats([r for r in rows if r['fault']=='none']),
                     by_type={k:stats([r for r in rows if r['category']==k])
                              for k in ('color','side','exclude','implicit')})
    pairs={p:{ref:paired(group('main',p,PICKS),group('main',ref,PICKS))
              for ref in ('rgb-color','rules')} for p in ORDER}
    def section(names,seeds):
        return {p:{v:stats(group(v,p,seeds)) for v in names} for p in BASES}
    return dict(main=main,pairs=pairs,
                drop=section(('once','neither','no-memory','no-diagnosis','main'),DROP),
                guard=section(('no-guard','main'),STOP),
                primitive=section(('main','skill','step'),PRIMITIVES),
                stress={p:{v:stats(group(v,p,STRESS)) for v in ('offset','slip')} for p in OPTIONS})


def write_md(summary,path):
    lines=['# 配对实验数据表','', '定义、限制及复现命令见[评测协议](../docs/protocol.md)。']
    def table(title,headers,rows):
        lines.extend(['','## '+title,'','| '+' | '.join(headers.split())+' |',
                      '|'+ '---|'*len(headers.split())])
        for cells in rows:
            lines.append('| '+' | '.join(map(str,cells))+' |')
    def fmt(v):
        return '—' if v is None else f'{v:.2f}'
    def rate(s):
        return f"{s['success']}/{s['n']} ({100*s['success']/s['n']:.2f}%)"
    m=summary['main']
    table('主实验 · 每组 16 次操作，另有 4 次停手',
          '策略 首选对 夹稳 提起 指定物入桶 误投 无故障/8 闭爪故障/8 停手/4',
          ([NAMES[p],s['first_correct'],s['grasp'],s['lift'],rate(s),s['wrong_bin'],
            s['clean']['success'],s['drop']['success'],s['stop']['success']] for p,s in m.items()))
    table('主实验 · 按指令分层，每列 4 次','策略 颜色 方位 排除 隐含 失败种子',
          ([NAMES[p],*[x['success'] for x in s['by_type'].values()],', '.join(map(str,s['failed_seeds'])) or '—']
           for p,s in m.items()))
    table('主实验 · 耗时（秒），仅计 16 次操作','策略 调用数 单次P50 单次P95 回合均推理 回合均仿真 回合均墙钟',
          ([NAMES[p],s['model_calls'],*[fmt(s[k]) for k in ('p50','p95','mean_s','mean_sim','mean_wall')]]
           for p,s in m.items()))
    table('同种子入桶差值 · 胜负均相对右侧基线','策略 基线 胜 负 平 差值百分点 模板重采样95%区间',
          ([NAMES[p],NAMES[q],v['wins'],v['losses'],v['ties'],fmt(v['pp']),
            ' ~ '.join(map(fmt,v['interval']))] for p,t in summary['pairs'].items() for q,v in t.items() if p!=q))
    def rows(section):
        for p,configs in summary[section].items():
            for v,s in configs.items():
                yield NAMES['rgb-color' if section=='stress' and p=='rgb' else p],v,s
    table('闭爪故障 · 每组 8 次','策略 设计 首次失手 补夹 重拍 换色 失手后成功 入桶 均仿真秒 均推理秒',
          ([p,v,s['miss'],s['reclose'],s['reobserve'],s['switch'],s['recovered'],rate(s),
            fmt(s['mean_sim']),fmt(s['mean_s'])] for p,v,s in rows('drop')))
    table('动作粒度 · 每组 8 次','策略 粒度 提起 入桶 调用数 均推理秒 中止原因',
          ([p,'task' if v=='main' else v,s['lift'],rate(s),s['model_calls'],fmt(s['mean_s']),
            ', '.join(f'{k} × {n}' for k,n in s['halts'].items()) or '—'] for p,v,s in rows('primitive')))
    table('停手门控 · 每组 4 次','策略 设计 正确停手 误投 调用数 均推理秒',
          ([p,v,rate(s),s['wrong_bin'],s['model_calls'],fmt(s['mean_s'])] for p,v,s in rows('guard')))
    table('窗口恢复逻辑 · 每组 4 次，模型等待期间冻结物理',
          '策略 扰动 首次失手 重拍 重新选物成功执行 失手后入桶 全组入桶 模型重规划调用 均推理秒',
          ([p,v,s['miss'],s['reobserve'],s['replanned'],str(s['recovered'])+'/'+str(s['miss']) if s['miss'] else '—',
            rate(s),s['model_replans'],fmt(s['mean_s'])] for p,v,s in rows('stress')))
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')


def draw(summary,path):
    """Static SVG with separate scales for outcomes and per-episode decoder costs."""
    items=summary['main']
    maximum=max(1,ceil(max(s['mean_s'] for s in items.values())))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 530" width="940" height="530" role="img">',
         '<title>相同 16 次抓取指令的入桶结果和回合均推理时间</title>',
         '<rect width="940" height="530" rx="16" fill="#101e2b"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#ecf4f8">']
    def text(x,y,label,size=14,color='#ecf4f8'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{label}</text>')
    def rect(x,y,w,h,fill):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{fill}"/>')
    text(26,39,'端侧策略的任务结果与推理成本',23)
    text(26,68,'相同 16 个操作回合，含 8 次闭爪故障。每格代表一次操作。',14,'#b4c9d8')
    for x,(color,label) in zip((196,282,354),[('#48d2b4','成功'),('#ff956c','误投'),('#496076','其他未完成')]):
        rect(x,91,13,13,color)
        text(x+19,103,label)
    text(26,103,'策略')
    text(525,103,'成功 / 总数')
    text(647,103,'每回合平均模型推理时间（秒）')
    for i,(p,s) in enumerate(items.items()):
        y=124+i*41
        if i%2==0:
            rect(14,y-7,910,34,'#172b3d')
        text(26,y+15,NAMES[p],15)
        for j in range(s['n']):
            col='#48d2b4' if j<s['success'] else '#ff956c' if j<s['success']+s['wrong_bin'] else '#496076'
            rect(196+j*19,y,16,19,col)
        text(530,y+15,f"{s['success']} / {s['n']}",15)
        rect(648,y+5,190*s['mean_s']/maximum,10,'#7ebcff')
        text(854,y+15,f"{s['mean_s']:.2f}",15)
    text(26,511,'G1-RUA-Bench   /   MuJoCo + SONIC     ·     物理在推理时暂停     ·     无模型调用计 0 秒',13,'#b4c9d8')
    svg.append('</g></svg>')
    path.write_text('\n'.join(svg)+'\n',encoding='utf8')


# The archived experiment predates the project rename. A byte comparison of
# the fingerprinted files confirmed that only three UI/CLI titles changed.
TITLE_ONLY_RENAME = (
    "3d218826652f7f124f761ada14d2a1a6c408947ef4f9dd652a7b1c50d18b2124",
    "c392c4ac2f93e2ea5566efa60696895c7502b0f1c0130a37c425c80395136b9d",
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=Path('reports'))
    args=parser.parse_args()
    meta=json.loads((args.input/'protocol.json').read_text())
    current = fingerprint()
    matches = meta['source']==current or (meta['source'], current)==TITLE_ONLY_RENAME
    if not matches or meta['episodes']!=len(list(matrix())):
        raise ValueError('source or design differs from measurement')
    if (args.input/'raw').is_dir():
        paths=sorted((args.input/'raw').glob('*.json'))
        rows=[json.loads(f.read_text()) for f in paths]
    else:
        with gzip.open(args.input/'episodes.jsonl.gz','rt',encoding='utf8') as f:
            rows=[json.loads(line) for line in f]
    data=validate(rows)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    summary=build(data)
    ordered=[data[k] for k in matrix()]
    records=list(map(flatten,ordered))
    with (out/'episodes.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    for name,value in [('protocol',meta),('summary',summary)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    blob=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in ordered)
    (out/'episodes.jsonl.gz').write_bytes(gzip.compress(blob.encode(),mtime=0))
    write_md(summary,out/'tables.md')
    draw(summary,out/'outcomes.svg')
    print('Validated',len(data),'paired episodes')


if __name__=='__main__':
    main()
