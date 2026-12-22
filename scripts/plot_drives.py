"""Align output events, drive requests and measured motion from an existing local run."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from drive_monitor import GROUPS,NAMES,THRESHOLD
from functools import lru_cache

@lru_cache(None)
def font(n):
    return ImageFont.truetype('.runtime/fonts/NotoSansCJK-Regular.ttc',n,index=2)

def plot(folder):
    row=json.loads((folder/'last.json').read_text())
    frames=[json.loads(line) for line in (folder/'drives.jsonl').read_text().splitlines()]
    n=len(frames)
    assert n and n==row['drives']['samples']==row['physical_steps']
    q=np.array([f['q'] for f in frames])
    drive=np.abs([f['ctrl'] for f in frames])
    delta=np.abs(q-q[np.maximum(0,np.arange(n)-5)])
    strength=drive/np.maximum(drive.max(axis=0),1e-7)
    movement=np.where(delta>=THRESHOLD,np.minimum(1,.35+.65*delta/(10*THRESHOLD)),0)
    base=np.array([23,35,52])
    teal=(63,225,185)
    blue=(103,182,255)
    white=(232,240,249)
    gold=(255,198,103)
    gray=(167,186,207)
    im=Image.new('RGB',(1520,1090),(12,21,33))
    draw=ImageDraw.Draw(im)
    def text(x,y,s,size=16,col=white,anchor='lm'):
        draw.text((x,y),s,font=font(size),fill=col,anchor=anchor)
    text(30,39,'G1    /    模型决策与关节驱动',29)
    fault={'slip':'提起滑落','none':'无注入故障','drop':'闭爪失效','offset':'定位偏移'}[row['fault']]
    text(1490,39,f"{row['strategy'].upper()}     ·     {fault}     ·     种子 {row['seed']}     ·     {n} 个控制周期",18,gray,'rm')
    w=561
    left=172
    right=858
    y0=184
    def top(i):
        return y0+i*23+sum(1 for _,a,b in GROUPS if i>=b)*7
    bottom=top(32)+20
    text(left,87,'驱动给定  /  绝对值占本行峰值',18,blue)
    text(right,87,'实际运动  /  近 100 ms 的位移幅度',18,teal)
    text(left+w+95,87,'给定峰值',16,gray,'rm')
    text(right+w+78,87,'运动跨度',16,gray,'rm')
    for g,a,b in GROUPS:
        text(25,top(a)+10,g,16,gray)
        for i in range(a,b):
            y=top(i)
            text(89,y+10,NAMES[i],15)
            peak=drive[:,i].max()*(1000 if i>=29 else 1)
            span=np.ptp(q[:,i])
            text(left+w+95,y+10,f"{peak:.2f} "+('mm' if i>=29 else 'Nm'),14,blue,'rm')
            text(right+w+78,y+10,f"{span:.1f}"+(' mm' if i>=29 else '°'),14,teal,'rm')
    for x,series,color in ((left,strength,blue),(right,movement,teal)):
        mat=np.stack([series[j:min(n,max(j+1,(t+1)*n//w))].max(axis=0) for t in range(w) for j in [t*n//w]])
        for i in range(33):
            pixels=base+mat[:,i,None]*(np.array(color)-base)
            im.paste(Image.fromarray(pixels.astype('uint8')[None,:,:]).resize((w,20)),(x,top(i)))
        prev=-100
        lane=0
        for c in row['calls']:
            t=c['step']-row['start_step']
            px=x+round(w*t/n)
            lane=1-lane if px-prev<80 else 0
            prev=px
            label={'target':'选物','tool':'动作','replan':'重抓'}[c['kind']]
            text(min(x+w-35,max(x+35,px)),124+lane*23,label+'  '+c['answer'],15,gold,'mm')
            draw.line((px,157,px,bottom),fill=gold,width=1)
        for k in range(6):
            xt=x+w*k//5
            text(xt,bottom+25,f'{n*.02*k/5:.1f}s',14,gray,'mm')
    text(28,1027,'金线标出策略返回时刻。蓝图逐行归一化，同一行越亮表示驱动给定越大。绿图亮起表示位移达到 0.2° 或 0.5 mm。',16,white)
    text(28,1059,'身体关节给定为力矩，夹爪给定为手指位置。运动跨度取全程最大值减最小值。各列展示时间区间内的最大幅度。',16,gray)
    im.save(folder/'overview.png')

for name in sys.argv[1:] or ['tmp/live']:
    plot(Path(name))
