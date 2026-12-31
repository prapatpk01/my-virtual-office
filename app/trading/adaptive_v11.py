"""Closed M5 signals. Profile approximates volume uniformly across each bar range."""
import math
from statistics import mean,pstdev
from .aegis import candle
from .adaptive_council import Opinion
from .adaptive_cost_audit import single_tp_plan,compare

def profile(rows,n=48):
    lo=min(r[3] for r in rows); hi=max(r[2] for r in rows)
    step=(hi-lo)/n
    if step<=0:raise ValueError("flat profile")
    bins=[0.]*n
    for _,o,h,l,c,v in rows:
        if h==l:
            bins[min(n-1,int((l-lo)/step))]+=v
        else:
            for i in range(n):
                bins[i]+=v*max(0,min(h,lo+(i+1)*step)-max(l,lo+i*step))/(h-l)
    total=sum(bins)
    if total<=0:raise ValueError("empty profile")
    poc=max(range(n),key=bins.__getitem__)
    a=b=poc; mass=bins[poc]
    while mass<.70*total:
        if b==n-1 or (a and bins[a-1]>=bins[b+1]):a-=1;mass+=bins[a]
        else:b+=1;mass+=bins[b]
    price=lambda i:lo+(i+.5)*step
    return dict(poc=price(poc),val=lo+a*step,vah=lo+(b+1)*step,
                vwap=sum((r[2]+r[3]+r[4])*r[5]/3 for r in rows)/total,
                hvn=[price(i) for i in range(1,n-1) if bins[i]>max(bins[i-1],bins[i+1],total/n)],
                lvn=[price(i) for i in range(1,n-1) if bins[i]<min(bins[i-1],bins[i+1],total/n)])

def extend(symbol,ops,plans,inds,rows,bar,price,fee,slip):
    base=symbol.split('/')[0]
    ops=list(ops)
    # Remove mirrored opinions. BTC gets actual strict SMC context, CL retains strict in E2.
    from .adaptive_council_shadow import context
    if base=="BTC":
        side,strong=context(inds.get("V9.2") or {})
        ops[1]=Opinion("V9.3S","SMC92",side,False,ops[2].fresh,strong)
        plans.pop("V9.3S",None)
    if base=="CL":
        ops[0]=Opinion("V9.3H-SK","TREND",fresh=False)
        plans.pop("V9.3H-SK",None)
    stale=ops+[Opinion("E4","BREAKOUT",fresh=False),Opinion("E5","AUCTION",fresh=False)]
    if len(rows)<73:return stale
    bars=[candle(r) for r in rows[-289:]]
    if (bars[-1][0]+300!=bar or any(not all(map(math.isfinite,r)) or r[5]<0 or
        not 0<r[3]<=min(r[1],r[4])<=max(r[1],r[4])<=r[2] for r in bars)
        or any(y[0]-x[0]!=300 for x,y in zip(bars[-25:],bars[-24:]))):return stale
    hist=bars[:-1]; _,o,h,l,c,v=bars[-1]
    avg=mean(r[5] for r in hist[-20:])
    atr=mean(max(y[2],x[4])-min(y[3],x[4]) for x,y in zip(hist[-15:],hist[-14:]))
    if avg<=0 or atr<=0:return stale
    rv=v/avg; closes=[r[4] for r in hist]
    if base=="CL":
        fast=mean(closes[-12:]);slow=mean(closes[-48:])
        side="LONG" if c>fast>slow else "SHORT" if c<fast<slow else "NEUTRAL"
        ops[0]=Opinion("V9.3H-SK","TREND",side,False,True,abs(fast-slow)>atr)
    def signal(name,family,sg,score,trigger,metrics):
        side="LONG" if sg>0 else "SHORT" if sg<0 else "NEUTRAL"
        inds[name]=dict(metrics,quality_score=score,trigger=trigger,atr=atr,rvol=rv)
        if sg and score>=75 and trigger and sg*(price-c)<=.65*atr:
            stop=(min(l,hist[-1][3])-.2*atr if sg>0 else max(h,hist[-1][2])+.2*atr)
            if 0<sg*(price-stop)<=.03*price and stop>0 and abs(price-c)<=.65*atr:
                p=single_tp_plan(dict(side=side,entry=price,sl=stop,style=family,trigger=trigger,
                                      quality=score,atr=atr,rvol=rv))
                audit=compare(name,base,p,"PASS",fee,slip)
                if audit and audit["proposed"]=="PASS" and audit["cost_r"]<=.25:
                    plans[name]=dict(p,net_rr=audit["net_rr"])
        return Opinion(name,family,side if score>=65 else "NEUTRAL",name in plans,True,score>=75)
    top=max(r[2] for r in hist[-20:]);bottom=min(r[3] for r in hist[-20:])
    squeeze=2*pstdev(closes[-20:])<1.5*atr
    sg=1 if c>top and c>o else -1 if c<bottom and c<o else 0
    expansion=h-l>1.2*atr and rv>=1.3
    e4=signal("E4","BREAKOUT",sg,85 if sg and expansion and squeeze else 65 if sg and expansion else 0,
              "Donchian squeeze breakout" if sg and expansion and squeeze else "",dict(top=top,bottom=bottom,squeeze=squeeze))
    vp=profile(hist)
    recent=hist[-12:];older=hist[-24:-12]
    def bounds(a):return max(r[2] for r in a),min(r[3] for r in a)
    hh,ll=bounds(recent);ph,pl=bounds(older)
    trend=1 if hh>ph and ll>pl else -1 if hh<ph and ll<pl else 0
    sg=1 if c>o else -1 if c<o else 0
    trigger=""
    if sg and sg==trend:
        edge=vp["val"] if sg>0 else vp["vah"]
        if l<=edge<=h and sg*(c-edge)>0:trigger="VAL reclaim" if sg>0 else "VAH rejection"
        elif l<=vp["poc"]<=h and sg*(c-vp["poc"])>0 and sg*(hist[-1][4]-vp["poc"])>0:trigger="POC pullback"
        elif any(l<=z<=h and sg*(c-z)>0 and sg*(hist[-1][4]-z)>0 for z in vp["lvn"]):trigger="LVN retest"
    rejection=(min(c,o)-l if sg>0 else h-max(c,o))>=abs(c-o)
    engulf=sg*(hist[-1][4]-hist[-1][1])<0 and sg*(c-hist[-1][1])>0 and sg*(o-hist[-1][4])<=0
    pa=rejection or engulf
    score=25*int(sg==trend and sg!=0)+25*bool(trigger)+20*pa+15*(rv>=1.2)+10*(sg*(c-vp["vwap"])>0)+5*(abs(price-c)<=.25*atr)
    vp.update(structure=trend,rejection=rejection,engulf=engulf,profile_bars=len(hist))
    e5=signal("E5","AUCTION",sg,score if trigger and pa and rv>=1 else 0,trigger,vp)
    return ops+[e4,e5]
