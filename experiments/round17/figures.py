"""Render both vector figures directly from the independently reconstructed CSV files."""
import csv
from pathlib import Path
from math import exp, log

DIR = Path(__file__).resolve().parent
BLUE, TEAL, ORANGE, DARK, GRAY, GRID = "#245ea4", "#00796c", "#bd531d", "#162e49", "#4a6074", "#d5dfe8"


def table(name):
    with (DIR/"tables"/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def start(h,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}">',
            f'<title>{title}</title>', '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">']


def txt(x,y,s,size=16,c=DARK,bold=400,anchor="start"):
    xml.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')


def line(x,y,x2,y2,c=GRID,w=1):
    xml.append(f'<path d="M{x:.1f} {y:.1f} L{x2:.1f} {y2:.1f}" stroke="{c}" stroke-width="{w}"/>')


def dot(x,y,c,r=4):
    xml.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="white" stroke-width="1"/>')


def finish(name):
    (DIR/name).write_text("\n".join(xml+["</g></svg>",""]),encoding="utf8")


panels = (("steps","固定 3,000 步"), ("time","等时间 120 秒"))
xml = start(622,"六个种子的分层误差比")
txt(30,42,"逐种子的相对 L2 误差比",26,DARK,700)
txt(30,74,"每行六个圆点按种子 1300 至 1305 从上到下微移。菱形和右侧数值为几何均值。横轴为对数刻度。",16,GRAY)
labels = [("10_vs_00","10 / 00    只换隐藏层"),("11_vs_01","11 / 01    再换隐藏层"),
          ("01_vs_00","01 / 00    只换首尾层"),("11_vs_10","11 / 10    再换首尾层"),
          ("11_vs_00","11 / 00    全网替换"),("hidden","H    隐藏层主效应"),
          ("endpoints","E    首尾层主效应"),("interaction","I     交互项（比值之比）")]
for j,(_,name) in enumerate(labels):
    y=161+j*50
    if j in (0,1,5):
        xml.append(f'<rect x="18" y="{y-24}" width="1084" height="49" fill="#f0f8f6"/>')
    txt(30,y+6,name,17,DARK,500)
    if j in (1,4,6):
        line(18,y+25,1102,y+25)
for k,(track,title) in enumerate(panels):
    base = 249+k*438
    def px(v):
        return base+340*log(v/.30)/log(2/.30)
    txt(base+175,114,title,20,DARK,700,"middle")
    for value in (.33,.5,.75,1,1.5,2):
        x=px(value)
        line(x,134,x,536,GRAY if value==1 else GRID,1.7 if value==1 else 1)
        txt(round(x),558,f"{value:g}",15,GRAY,500,"middle")
    for j,(key,name) in enumerate(labels):
        vs=[float(r[key]) for r in table("effects_12") if r["track"]==track]
        y=161+j*50
        for i,v in enumerate(vs):
            dot(px(exp(v)),y-18+5.5*i,BLUE if j==7 else (TEAL if v<0 else ORANGE),4.0)
        m=exp(sum(vs)/6)
        x=px(m)
        xml.append(f'<path d="M{x:.1f} {y+10} l6 6 -6 6 -6 -6Z" fill="{DARK}" stroke="white" stroke-width="1.4"/>')
        txt(base+411,y+6,f"{m:.3f}",17,DARK,700,"end")
txt(30,598,"前七行小于 1 表示误差更低。交互项小于 1 表示首尾层用 Mori 时，换入隐藏层 Mori 的相对效果更好。",16,GRAY)
finish("effects.svg")

xml=start(424,"两条轨道的网格最大绝对误差")
txt(30,42,"隐藏层使用 Mori 的两组，网格峰值在每个种子内都更低",24,DARK,700)
txt(30,76,"128 × 128 中点网格最大绝对误差，越低越好",16,GRAY)
for i,(lab,color) in enumerate([("00",BLUE),("01",BLUE),("10",TEAL),("11",TEAL)]):
    x=762+83*i
    if i%2:
        xml.append(f'<rect x="{x-5}" y="65" width="10" height="10" fill="{color}"/>')
    else:
        dot(x,70,color,6)
    txt(x+12,76,lab,17)
for k,(track,title) in enumerate(panels):
    x=80+544*k
    txt(x+223,121,title,19,DARK,700,"middle")
    def py(v):
        return 360-1200*v
    for i in range(4):
        v=i*.05
        line(x,py(v),x+446,py(v))
        txt(x-10,py(v)+5,f"{v:.2f}",14,GRAY,400,"end")
    for i,seed in enumerate(range(1300,1306)):
        b={r["arm"]:float(r["linf"]) for r in table("trials_48") if r["track"]==track and int(r["seed"])==seed}
        u=x+37+74*i
        txt(u,388,seed,15,GRAY,400,"middle")
        line(u,py(min(b["00"],b["01"])),u,py(max(b["10"],b["11"])),"#a4b5c3",2)
        for a in ("00","01","10","11"):
            color=TEAL if a[0]=="1" else BLUE
            if a[1]=="0":
                dot(u-7,py(b[a]),color,6)
            else:
                xml.append(f'<rect x="{u+2}" y="{py(b[a])-5:.1f}" width="10" height="10" fill="{color}"/>')
finish("peak.svg")
