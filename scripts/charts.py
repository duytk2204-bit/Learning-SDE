"""Offline vector plots. Each point carries its unrounded value as a tooltip."""
import math
from html import escape
from statistics import mean

COLORS = "#16698c #c54725 #19805c #7952a1 #b37a06 #364361 #d2518d #258d9c #755139 #618026 #111111".split()
MODELS = dict(zip("rnn0 lstm0 sig_olr sig_rnn logsig_rnn".split(), "RNN0 LSTM0 Sig-OLR Sig-RNN Logsig-RNN".split()))


def text(x,y,s,anchor="middle",size=14):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{escape(str(s))}</text>'


def panel(title,xs,series,log=True,logx=False,labels=None,mode="line"):
    vals = [v for row in series.values() for v in row if v is not None]
    transform = math.log10 if log else float
    low,high = transform(min(vals)),transform(max(vals))
    if mode=="bars":
        low = 0
    span = high-low or 1
    y = lambda v: 285-235*(transform(v)-low)/span
    u = [math.log10(v) for v in xs] if logx else (list(xs) if all(isinstance(v,(int,float)) for v in xs) else list(range(len(xs))))
    xx = [100+760*(v-u[0])/(u[-1]-u[0]) for v in u]
    svg = [text(65,24,title,"start",17)]
    for i in range(6):
        val = low+span*i/5
        t = 285-47*i
        svg += [f'<path d="M85 {t}H880" stroke="#d8e2e7"/>',text(77,t+4,f"{10**val if log else val:.3g}","end",13)]
    prev = -100
    for i,x in enumerate(xx):
        if x-prev>36 and (len(xs)<20 or i%5==0):
            svg.append(text(x,308,(labels or xs)[i],size=12))
            prev=x
    for j,(name,row) in enumerate(series.items()):
        color = COLORS[j%len(COLORS)]
        svg += [f'<path d="M905 {53+j*22}h20" stroke="{color}" stroke-width="3"/>',text(932,58+j*22,name,"start",13)]
        pts = [(x,y(v),v) for x,v in zip(xx,row) if v is not None]
        if mode=="line":
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="'+" ".join(f"{x:.2f},{t:.2f}" for x,t,v in pts)+'"/>')
        for x,t,v in pts:
            tag=f'<title>{escape(name)} · {v:.8g}</title>'
            if mode=="bars":
                svg.append(f'<rect x="{x-9}" y="{t}" width="18" height="{285-t}" fill="{color}" opacity=".58">{tag}</rect>')
            else:
                svg.append(f'<circle cx="{x}" cy="{t}" r="3.4" fill="{color}">{tag}</circle>')
    return "".join(svg)


def render(load,folder):
    def save(key,*blocks):
        height = len(blocks)*330
        data = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 {height}" font-family="Arial,sans-serif" fill="#183850"><rect width="100%" height="100%" fill="white"/>'
        data += "".join(f'<g transform="translate(0,{330*i})">{b}</g>' for i,b in enumerate(blocks))
        (folder/f"{key}.svg").write_text(data+"</svg>\n",encoding="utf8")

    save("2.1",'<path d="M300 270V50H800Z" fill="#ffe2bc"/><path d="M300 270H800V50Z" fill="#c2e5f1"/><path d="M300 270V50H800" stroke="#a53b17" fill="none" stroke-width="4"/><path d="M300 270H800V50" stroke="#126790" fill="none" stroke-width="4"/><path d="M300 270L800 50" stroke="#193855" stroke-dasharray="7 4"/>'+text(280,290,"(0,0)")+text(815,40,"(a,b)")+text(420,115,"−ab/2",size=22)+text(660,220,"+ab/2",size=22))
    flow = ""
    for i,(a,b) in enumerate([("Quỹ đạo (t,Wₜ)","1.001 điểm"),("Chia đều","N = 4 đoạn"),("Log-signature","m = 4 · 8 chiều"),("LSTM · h = 64","4 bước"),("Dự báo","Ŷ(T)")]):
        x=115+230*i
        flow += f'<rect x="{x-92}" y="108" width="184" height="102" rx="10" fill="#e3f2f5" stroke="#226688"/>'+text(x,151,a,size=18)+text(x,179,b,size=16)
        if i<4:
            flow+=text(x+115,167,"→",size=29)
    save("3.1",flow)
    an=lambda n:load("seminar/analytic/"+n)
    main=load("seminar/summary/main")
    grid=load("seminar/summary/grid")
    means=lambda cells:[c.get("mean") for c in cells]
    baseline=load("table2_T1/table2")["regimes"]
    plots=[]
    for reg,title,paper in [("high_frequency","50k",[2.25,2.40,2.14]),("downsampling","1k",[7.79,3.69,2.55,2.16]),("missing_data","1k · khuyết 5%",[16.40,3.75,3.05,2.91])]:
        keys=["rnn0","sig_olr","sig_rnn","logsig_rnn"][-len(paper):]
        runs=[[r["test_mse"]*1e6 for r in baseline[reg][k]["runs"]] for k in keys]
        series={"Công bố":paper}
        for j in range(3):
            series[f"Seed {j}"]=[r[j] if j<len(r) else None for r in runs]
        plots.append(panel(title+" · MSE × 10⁶",[MODELS[k] for k in keys],series,mode="dots"))
    save("3.2",*plots)
    dist=an("olr_floor")["distribution"]
    values={k:dist[f"{k}|1k|2000/200"]["values"] for k in ("strat","ito")}
    allv=sum(list(values.values()),[])
    low,high=math.log10(min(allv))-.02,math.log10(max(allv))+.02
    width=(high-low)/40
    hist={}
    for name,row in values.items():
        hist[name]=[0]*40
        for v in row:
            hist[name][int((math.log10(v)-low)/width)]+=1
    save("3.3",panel("Số bộ dữ liệu · MSE × 10⁶ (log) · mốc công bố 2,25 và 3,69",[f"{10**(low+(j+.5)*width):.2f}" for j in range(40)],hist,False,mode="bars"))
    steps=main["steps"]
    ks=steps["K"]
    lines={MODELS[k]:means(steps["clean"][k]) for k in ("rnn0","lstm0")}
    lines["Bayes"]=[an("bayes")["T1"]["K"][str(k)]["risk"] for k in ks]
    save("3.4",panel("MSE × 10⁶ theo K",ks,lines,logx=True))
    cells=an("truncation")["cells"]
    ms=list(range(1,11))
    save("3.5",panel("MSE × 10⁶ theo bậc m",ms,{f"n = {n}":[cells.get(f"m{m}|n{n}",{}).get("test_mse") for m in ms] for n in (100,200,400,800,1600,8000)}))
    save("3.6",*(panel(f"Logsig-RNN · T = {t} · MSE × 10⁶ theo N",grid["N"],{f"m = {m}":means([grid["cells"].get(f"T{t}|logsig_rnn|N{n}|m{m}",{}) for n in grid["N"]]) for m in range(1,6)},logx=True) for t in (1,10)))
    demo=load("demo")
    w=demo["w"]
    obs=[j for j in range(len(w)) if j not in demo["missing"]]
    fills={k:w.copy() for k in ["Gán 0","Trung bình","LOCF","Tuyến tính"]}
    for j in demo["missing"]:
        a=max(i for i in obs if i<j)
        b=min(i for i in obs if i>j)
        for row,v in zip(fills.values(),[0,mean(w[i] for i in obs),w[a],w[a]+(w[b]-w[a])*(j-a)/(b-a)]):
            row[j]=v
    save("3.7",*(panel("Đường Brown và "+k,range(len(w)),{"Gốc":w,k:row},False) for k,row in fills.items()),panel("Số gia sau điền",range(1,len(w)),{k:[b-a for a,b in zip(row,row[1:])] for k,row in fills.items()},False))
    plots=[]
    for rate in (5,20,50):
        keys=list(dict.fromkeys(k for n in ("imputation6","imputation9") for k in main[n]["rnn0"] if k.startswith(f"mcar{rate:02d}_")))
        series={label:[(main["imputation9"][m].get(k) or main["imputation6"][m][k])["ratio"] for k in keys] for m,label in MODELS.items()}
        plots.append(panel(f"r = {rate}% · MSE / MSE đầy đủ",[k.split("keep_")[1] for k in keys],series))
    save("3.8",*plots)
    rate=main["rate"]
    rs=rate["rates"]
    sig=list(MODELS)[2:]
    save("3.9",panel("MSE × 10⁶ theo r",rs,{MODELS[k]+" "+mode:means(rate[mode][k]) for k in sig for mode in ("a","b")}))
    c=an("baselines")["labels"]["strat"]["mean_y2"]*1000
    diff={MODELS[k]:[b["mean"]-a["mean"] for a,b in zip(rate["a"][k],rate["b"][k])] for k in sig}
    diff["C r/(1−r)"]=[c*r/(1-r) for r in rs]
    diff["C g trung bình"]=[c*rate["info"][str(r)]["mean_trailing_gap"] for r in rs]
    save("3.10",panel("MSE tăng thêm × 10⁶ theo r",rs,diff,min(sum(diff.values(),[]))>0))
    mech=main["mechanism"]
    save("3.11",panel("MSE × 10⁶ theo cơ chế khuyết",[k.split("20")[0].upper() for k in mech],{label:means([row[m] for row in mech.values()]) for m,label in MODELS.items()}))
    dose=main["dose"]
    save("3.12",*(panel(title+" · MSE × 10⁶ theo s (0 vẽ tại 0,01)",[max(.01,v) for v in dose["levels"]],{label:means(dose[mode][k]) for k,label in MODELS.items()},logx=True) for mode,title in [("retrain","Huấn luyện lại"),("frozen","Cố định trọng số")]))
    den=main["denoise"]
    plots=[]
    for key,levels,methods in [("A",[.03,.1,.3,1],["none","relinear","kalman","hampel","movavg5"]),("B",[.01,.03,.1],["none","kalman","kalman_end10"])]:
        for m in sig:
            plots.append(panel(f"{key} · {MODELS[m]} · MSE × 10⁶ theo s",levels,{method:means([den[f"den{key}_s{s}_{method}"][m] for s in levels]) for method in methods},logx=True))
    save("3.13",*plots)
    ext=load("seminar/summary/ext")
    xs=ext["ou_pi"]["steps"]["K"]
    series={k:means(v["steps"]["lstm0"]) for k,v in ext.items()}
    series["paper_pi"]=[lines["LSTM0"][ks.index(k)] for k in xs]
    save("3.14",panel("LSTM0 · MSE × 10⁶ theo K",xs,series,logx=True))
    eq=an("ext_bayes")["equations"]
    gen=an("gen_floor")["equations"]
    for key,group in [("3.15",eq),("3.16",dict(paper_pi=eq["paper_pi"],**gen))]:
        xs=sorted({int(x) for v in group.values() for x in v["K"]})
        save(key,panel("Rủi ro Bayes × 10⁶ theo K",xs,{k:[v["K"].get(str(x),{}).get("risk") for x in xs] for k,v in group.items()},logx=True))
