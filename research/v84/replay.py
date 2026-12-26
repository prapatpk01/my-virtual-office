"""Historical Adaptive native bot replay, no exchange/API calls.
Executes exact git snapshots of the closed-candle indicator and position state machines.
Common independent simulated ledger, normalized portfolio caps, fee/slippage/funding.
"""
from __future__ import annotations
import sys,os,math,json,bisect,collections,types,subprocess,inspect,concurrent.futures,datetime,traceback
from pathlib import Path
# Standalone historical research loader (no repository checkout, no API).
from trading import aegis
from pathlib import Path
import hashlib
ROOT=Path(os.environ.get("V84_DATA_DIR","/tmp/adaptive-regime-market"))
RESULT=Path(os.environ.get("V84_OUTPUT_DIR","./v84-results"))
RESULT.mkdir(parents=True,exist_ok=True)
SYMS=("BTCUSDT","SOLUSDT","XAUUSDT","CLUSDT")
FEE=.0006;SLIP=.0001
def utc(x):return int(datetime.datetime.fromisoformat(x+"T00:00:00+00:00").timestamp())
def load(sym):
    p=ROOT/(sym+"-5m.json")
    raw=[aegis.candle(row) for row in json.loads(p.read_text())]
    assert raw and all(b[0]-a[0]==300 for a,b in zip(raw,raw[1:]))
    meta=ROOT/"metadata.json"
    if meta.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(meta.read_text())[sym]["sha256"]
    return raw,{}
def aggregate(rows,tf):
    chunks=collections.defaultdict(list)
    for r in rows:chunks[int(r[0]//tf*tf)].append(r)
    return [(t,z[0][1],max(x[2] for x in z),min(x[3] for x in z),z[-1][4],sum(x[5] for x in z)) for t,z in sorted(chunks.items()) if len(z)==tf//300]
def root(sym):return sym.replace("USDT","")
def modeled_funding(sym,t):
    rate,period={"BTC":(.0001,28800),"SOL":(.0001,28800),"XAU":(.0001711,14400),"CL":(.000406,14400)}[root(sym)]
    return (rate,) if t%period==0 else None
def fund_rates(sym):return {},0,0
from zoneinfo import ZoneInfo
NY=ZoneInfo("America/New_York")
def session(symbol,t):
    if root(symbol) not in ('XAU','XAG','CL','WTI','BRENT'):return True
    d=datetime.datetime.fromtimestamp(t,NY)
    return d.weekday()<4 or (d.weekday()==4 and d.hour<17) or (d.weekday()==6 and d.hour>=17)
class Candle(tuple):
    __slots__=()
    timestamp=property(lambda s:s[0]);open=property(lambda s:s[1]);high=property(lambda s:s[2]);low=property(lambda s:s[3]);close=property(lambda s:s[4]);volume=property(lambda s:s[5])
def cast(r):return Candle((int(r[0]*1000),*r[1:]))
def module(commit,file):
    if commit!="0c96fd4":raise ValueError("Only the V8.4 native foundation is retained")
    path=Path(__file__).with_name({"indicator_engine.py":"native_indicator.py","adaptive_trading_bot.py":"native_bot.py"}[file])
    name="v84_native_"+path.stem
    m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m
    exec(compile(path.read_text(),str(path),"exec"),m.__dict__)
    return m
def memoize(mod):
    # Closed higher-TF inputs repeat. Native function output is identical;
    # shallow copy protects top-level metadata from caller changes.
    for name in ('_tss_4h','_trend_1h','_structure_15m','_context_15m','_amd_15m','_amd_5m'):
        if not hasattr(mod,name):continue
        orig=getattr(mod,name);cache={}
        def make(orig,cache):
            def f(rows,*a):
                if not rows:return orig(rows,*a)
                k=(tuple(rows),repr(a))
                if k not in cache:
                    if len(cache)>64:cache.clear()
                    cache[k]=orig(rows,*a)
                x=cache[k];return x.copy() if isinstance(x,dict) else x
            return f
        setattr(mod,name,make(orig,cache))
def fastmemo_exact(m):
    original=m.compute;cache={}
    def wrow(orig):
        def f(rows,*a,**kw):
            k=(orig.__name__,len(rows),rows[0][0] if rows else 0,rows[-1][0] if rows else 0,a,tuple(sorted(kw.items())))
            if k not in cache:cache[k]=orig(rows,*a,**kw)
            v=cache[k]
            return list(v) if isinstance(v,list) else (list(v[0]),v[1]) if isinstance(v,tuple) and isinstance(v[0],list) else v
        return f
    def wvec(orig):
        def f(vals,*a,**kw):
            k=(orig.__name__,tuple(vals),a,tuple(sorted(kw.items())))
            if k not in cache:cache[k]=orig(vals,*a,**kw)
            v=cache[k];return list(v) if isinstance(v,list) else v
        return f
    for n in ('_series','_atr'):
        if hasattr(m,n):setattr(m,n,wrow(getattr(m,n)))
    for n in ('ema','_rma','_rsi','_macd_hist','_wma','_sma'):
        if hasattr(m,n):setattr(m,n,wvec(getattr(m,n)))
    def comp(*a):
        cache.clear();return original(*a)
    m.compute=comp
class Reject(Exception):pass
class NativeBook:
    def __init__(self,name,commit,mode,fee,slip):
        self.name=name;self.commit=commit;self.mode=mode;self.fee=fee;self.slip=slip;self.cash=1000.;self.peak=1000.;self.dd=0.;self.day=-1;self.daybase=1000.
        self.pos={};self.marks={};self.trades=[];self.counts=collections.Counter();self.t=0;self.ref=0.;self.at_bar=False;self.phase='';self.bots={};self.lastind={};self.slots=0;self.sides={};self.used=0.;self.bar_eq=1000.;self.bar_cash=1000.;self.allow=True;self.shock=None
        self.mod=module(commit,'adaptive_trading_bot.py')
        self.mod.time=types.SimpleNamespace(time=lambda:self.t,monotonic=lambda:self.t)
        # Native paper-mode accounting is not trusted as cross-version comparable;
        # callbacks never contact exchange. Independent ledger charges exactly once.
        for sym in SYMS:
            kwargs=dict(margin_usdt=20.,leverage=20,paper=True,state_file='',execution_callback=lambda kind,payload,sym=sym:self.callback(sym,kind,payload),risk_usdt=5.)
            sig=inspect.signature(self.mod.TradingBot)
            if not any(x.kind==inspect.Parameter.VAR_KEYWORD for x in sig.parameters.values()):kwargs={k:v for k,v in kwargs.items() if k in sig.parameters}
            b=self.mod.TradingBot(sym.replace('USDT','/USDT:USDT'),**kwargs)
            self.bots[sym]=b
    def equity(self):
        return self.cash+sum(p['remaining']*(p['sg']*(self.marks.get(sym,p['entry'])-p['fill'])-self.marks.get(sym,p['entry'])*self.fee) for sym,p in self.pos.items())
    def start(self,t):
        self.t=t;self.slots=len(self.pos);self.sides={s:p['side'] for s,p in self.pos.items()};self.used=sum(p['remaining']*p['entry']/20 for p in self.pos.values());self.bar_eq=self.equity();self.bar_cash=self.cash
        if t//86400>self.day:self.day=t//86400;self.daybase=self.bar_eq
    def callback(self,sym,kind,payload):
        b=self.bots[sym]
        if kind.startswith('OPEN'):
            if not self.allow or not session(sym,self.t):self.counts['BLOCK:SESSION_AEGIS']+=1;raise Reject()
            if self.slots>=2:self.counts['BLOCK:PORTFOLIO_CAP']+=1;raise Reject()
            if self.bar_eq<=.98*self.daybase or self.bar_eq<=.85*self.peak:self.counts['BLOCK:LOSS_GUARD']+=1;raise Reject()
            side=str(payload.get('direction') or kind.split('_')[-1]).upper();sg=1 if side=='LONG' else -1
            if root(sym) in ('BTC','SOL') and any(root(k) in ('BTC','SOL') and val==side for k,val in self.sides.items()):self.counts['BLOCK:CORRELATION']+=1;raise Reject()
            price=self.ref;stop=float(payload['sl']);target=float(payload.get('tp1') or payload.get('tp') or payload.get('tp2') or 0)
            if price<=0 or sg*(price-stop)<=0 or (target>0 and sg*(target-price)<=0):self.counts['BLOCK:GAP_INVALID_GEOMETRY']+=1;raise Reject()
            fill=price*(1+sg*self.slip);stopfill=stop*(1-sg*self.slip);unit=sg*(fill-stopfill)+self.fee*(fill+stopfill)
            budget=min(5.,.005*min(self.bar_cash,self.bar_eq));margin=min(20.,.95*max(0.,min(self.bar_cash,self.bar_eq)-self.used))
            native=float(payload.get('size') or 0)
            qty=min(native,budget/unit,margin*20/price)
            if not math.isfinite(qty) or qty<=0:self.counts['BLOCK:SIZE']+=1;raise Reject()
            fee=fill*qty*self.fee
            # Respect historical geometry, while normalizing actual quantity down.
            payload['size']=qty
            if 'net_risk_usdt' in payload:payload['net_risk_usdt']=qty*unit
            self.pos[sym]=dict(side=side,sg=sg,entry=price,fill=fill,remaining=qty,initial=qty,pnl=-fee,fees=fee,gross=0.,funding=0.,risk=qty*unit,opened=self.t,stop=stop,style=str(payload.get('style') or payload.get('strategy') or 'UNKNOWN'),trigger=str(payload.get('trigger') or '-'),tp1=False)
            self.cash-=fee;self.slots+=1;self.sides[sym]=side;self.used+=qty*price/20;self.bar_cash-=fee;self.bar_eq-=fee;self.counts['OPEN']+=1
            return {'_filled_coins':qty,'_entry_avg_px':price,'paper':True}
        if kind.startswith('CLOSE'):
            p=self.pos.get(sym)
            if not p:raise RuntimeError('close without independent ledger')
            partial=kind=='CLOSE_PARTIAL';qty=min(float(payload.get('size') or p['remaining']),p['remaining']) if partial else p['remaining']
            px=self.ref if self.phase in ('BAR','OPEN_CHECK','END') else float(payload.get('price') or self.ref)
            # During intrabar checks the selected exact threshold is the reference.
            if self.phase=='INTRABAR':px=self.ref
            if not math.isfinite(px) or px<=0:raise RuntimeError('bad close')
            fill=px*(1-p['sg']*self.slip);fee=qty*fill*self.fee;gross=qty*p['sg']*(fill-p['fill']);net=gross-fee
            p['remaining']-=qty;p['pnl']+=net;p['fees']+=fee;p['gross']+=gross;self.cash+=net;reason=str(payload.get('reason') or kind)
            self.counts['EXIT:'+reason]+=1
            if partial and p['remaining']>1e-10:
                p['tp1']|=reason=='TP1'
            else:
                self.trades.append(dict(symbol=sym,side=p['side'],style=p['style'],trigger=p['trigger'],pnl=p['pnl'],gross=p['gross'],fees=p['fees'],funding=p['funding'],r=p['pnl']/p['risk'],reason=reason,entry_ts=p['opened'],exit_ts=self.t,tp1=p['tp1']))
                self.pos.pop(sym)
            return None
        # In PAPER all exchange protection callbacks are inert.
        self.counts['OTHER_CALLBACK:'+kind]+=1;return None
    def sync(self,sym):
        b=self.bots[sym];p=getattr(b,'position',None);r=self.pos.get(sym)
        if bool(p)!=bool(r):raise RuntimeError(f'native/ledger position mismatch {sym}')
        if p:
            if abs(float(p.size)-r['remaining'])>1e-7:
                self.counts['NORMALIZED_SIZE']+=1;p.size=r['remaining']
                if self.t==r['opened'] and hasattr(p,'initial_size'):p.initial_size=r['initial']
    def check(self,sym,price,phase):
        b=self.bots[sym]
        if not b.position:return
        self.phase=phase;self.ref=float(price)
        if hasattr(b,'check_price'):
            b.check_price(float(price))
        elif sym in self.lastind:
            # V12.1 only implements protective SL/TP within on_bar.
            i,i1,i4=self.lastind[sym]
            b.on_bar(i,i1,i4,float(price))
        self.sync(sym)
    def favorable(self,sym,price,phase):
        b=self.bots[sym]
        for _ in range(4):
            p=b.position
            if not p:return
            sg=1 if p.direction=='LONG' else -1
            levels=[]
            if getattr(p,'tp1',None) and not getattr(p,'tp1_hit',False):levels.append(float(p.tp1))
            if getattr(p,'tp2',None) and not getattr(p,'tp2_hit',False):levels.append(float(p.tp2))
            if getattr(p,'tp',None) and not getattr(p,'tp2_hit',False):levels.append(float(p.tp))
            valid=[x for x in levels if x>0 and sg*(price-x)>=0]
            if not valid:return
            level=min(valid,key=lambda x:sg*x)
            size=float(p.size);flags=(getattr(p,'tp1_hit',False),getattr(p,'tp2_hit',False));self.check(sym,level,phase)
            if b.position and float(b.position.size)==size and (getattr(b.position,'tp1_hit',False),getattr(b.position,'tp2_hit',False))==flags:return
    def step(self,sym,bar,features=None,funding=None,shock=None):
        t,o,h,l,c,v=bar;t=int(t);self.t=t;self.marks[sym]=o;b=self.bots[sym];before=b.position
        if before and funding is not None:
            p=self.pos[sym];rate=funding[0] if isinstance(funding,tuple) else p['sg']*funding;amt=-p['remaining']*o*rate;self.cash+=amt;p['pnl']+=amt;p['funding']+=amt
        if before:
            sg=1 if before.direction=='LONG' else -1
            if sg*(o-float(before.sl))<=0:self.check(sym,o,'OPEN_CHECK')
            else:self.favorable(sym,o,'INTRABAR')
        if features is not None:
            self.lastind[sym]=features
            i,i1,i4=features
            self.allow=True
            if not (before and not b.position):
                self.phase='BAR';self.ref=o
                try:b.on_bar(i,i1,i4,price=o)
                except Reject:
                    if b.position and sym not in self.pos:raise RuntimeError('rejected native entry mutated position')
                self.sync(sym)
        p=b.position
        if p:
            sg=1 if p.direction=='LONG' else -1;adverse=l if sg==1 else h;fav=h if sg==1 else l
            self.t=t+299
            if sg*(adverse-float(p.sl))<=0:self.check(sym,float(p.sl),'INTRABAR')
            if b.position:
                # Manage each actual native target, then conservatively allow
                # the newly tightened stop to be touched before a further target.
                for _ in range(4):
                    p=b.position
                    if not p:break
                    levels=[]
                    if getattr(p,'tp1',None) and not getattr(p,'tp1_hit',False):levels.append(float(p.tp1))
                    if getattr(p,'tp2',None) and not getattr(p,'tp2_hit',False):levels.append(float(p.tp2))
                    if getattr(p,'tp',None) and not getattr(p,'tp2_hit',False):levels.append(float(p.tp))
                    valid=[x for x in levels if x>0 and sg*(fav-x)>=0]
                    if not valid:break
                    size=float(p.size);flags=(getattr(p,'tp1_hit',False),getattr(p,'tp2_hit',False))
                    self.check(sym,min(valid,key=lambda x:sg*x),'INTRABAR')
                    if not b.position:break
                    if float(b.position.size)==size and (getattr(b.position,'tp1_hit',False),getattr(b.position,'tp2_hit',False))==flags:break
                    if sg*(adverse-float(b.position.sl))<=0:self.check(sym,float(b.position.sl),'INTRABAR');break
        self.marks[sym]=c;eq=self.equity();self.peak=max(self.peak,eq);self.dd=max(self.dd,(self.peak-eq)/self.peak)
    def finish(self,t):
        self.t=t;self.phase='END'
        final_equity=self.equity();open_count=len(self.pos)
        self.dd=max(self.dd,(self.peak-final_equity)/self.peak);net=sum(p['pnl'] for p in self.trades)
        def metrics(rows):
            vals=[x['pnl'] for x in rows];w=sum(x for x in vals if x>0);l=-sum(x for x in vals if x<0)
            return dict(n=len(vals),wins=sum(x>0 for x in vals),losses=sum(x<0 for x in vals),net=round(sum(vals),6),pf=round(w/l,5) if l else None,gross_win=round(w,6),gross_loss=round(l,6),avg_r=round(sum(x['r'] for x in rows)/max(1,len(rows)),6),
                       fees=round(sum(x['fees'] for x in rows),6),funding=round(sum(x['funding'] for x in rows),6))
        r=metrics(self.trades);r.update(final_equity=final_equity,open_count=open_count,dd=self.dd*100,counts=dict(self.counts),symbol={s:metrics([x for x in self.trades if x['symbol']==s]) for s in SYMS},trades=self.trades)
        return r

def run_group(args):
    group,windows,stress=args;out={n:{} for n,_,_ in group};mode=group[0][2];commit=group[0][1]
    os.environ['PAPER_FEE_RATE']=str(FEE*stress);os.environ['PAPER_SLIPPAGE_RATE']=str(SLIP*stress)
    mod=module(commit,'indicator_engine.py');memoize(mod)
    if mode=='5' and os.getenv('FAST_MEMO')=='1':fastmemo_exact(mod)
    raw={s:load(s)[0] for s in SYMS};fund={s:fund_rates(s) for s in SYMS}
    tf={s:{x:aggregate(raw[s],x) for x in (900,3600)} for s in SYMS}
    for w,(start,end) in windows.items():
        try:
            books=[NativeBook(n,h,m,FEE*stress,SLIP*stress) for n,h,m in group]
            if mode!="5":raise ValueError("V8.4 uses closed M5 only")
            bars=raw
            xf={s:{300:[cast(x) for x in raw[s]],900:[cast(x) for x in tf[s][900]],3600:[cast(x) for x in tf[s][3600]]} for s in SYMS}
            xt={s:{k:[int(x[0])//1000+k for x in vv] for k,vv in xf[s].items()} for s in SYMS}
            ev={s:{int(r[0]):r for r in bars[s] if start<=r[0]<end} for s in SYMS}
            cad=300
            step=300
            # Higher-timeframe compute cache for pre-SMC variants.
            oldcache={}
            for t in range(start,end,step):
                for b in books:b.start(t)
                for s in SYMS:
                    row=ev[s].get(t)
                    if not row:continue
                    feat=None;shock=None
                    if t%cad==0:
                        def cut(k,n):
                            x=bisect.bisect_right(xt[s][k],t);return xf[s][k][max(0,x-n):x]
                        c5=cut(300,179);feat=(mod.compute(c5,cut(900,139),cut(3600,89)),None,None)
                    rate=modeled_funding(s,t)
                    for b in books:b.step(s,row,feat,rate,shock)
                if t%86400==0 and (t-start)//86400%5==0:print('PROGRESS',group[0][0],w,(t-start)//86400,flush=True)
            for b in books:
                r=b.finish(end);out[b.name][w]=r
                print('RESULT',b.name,w,r['n'],r['net'],r['pf'],round(r['dd'],2),flush=True)
        except Exception as exc:
            for n,_,_ in group:out[n][w]={'error':str(exc),'traceback':traceback.format_exc()[-3000:]}
            print('ERROR',group,w,type(exc).__name__,str(exc),flush=True)
    for n,_,_ in group:
        fn=RESULT/(n.replace(' ','_').replace('.','_')+'_'+next(iter(windows))+'_'+str(stress)+'.json')
        fn.write_text(json.dumps(dict(name=n,results=out[n]),indent=2))
    return out

