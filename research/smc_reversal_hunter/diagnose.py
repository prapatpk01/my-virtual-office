from run_backtest import *
def diag(sym):
 m=source(sym)
 m15,h1,h4=[aggregate(m,step) for step in (900,3600,14400)]
 events=[];candidate_times(m,events);counts={'30':collections.Counter(),'60':collections.Counter()};levels=[]
 for s,side,br,rejection,j in events:
  if not START60<=m[j].t<END:continue
  long=side=='LONG'; at=m[s].t
  h4pre=[b for b in h4 if b.t<=at]
  h1pre=[b for b in h1 if b.t<=at]
  # ordered causes as implemented; shock is at confirmation
  if not entry_session(sym,m[j].t):reason='COMMODITY_SESSION'
  elif shock(m,j):reason='SHOCK'
  elif mod._bias(h4pre)!=side:reason='H4_DOW_DIRECTION'
  else:
   hi,lo=mod._pivots(h4pre)
   mid=(hi[-1][1]+lo[-1][1])/2 if hi and lo else None
   if mid is None or (m[s].l>mid if long else m[s].h<mid):reason='H4_PREMIUM_DISCOUNT'
   elif mod._context(h1,h4,at,side,m[s]) is None:reason='NO_ACTIVE_HTF_ZONE'
   else:
    ph,pl=mod._pivots(m[:s]);p=(pl if long else ph)[-1][1]
    atr=mod._atr(m[:s]);ex=m[s].l if long else m[s].h
    pattern=abs(ex-p)<=.25*atr or any(mod._pattern(m[k-1],m[k],side) for k in range(s,min(s+2,br)+1))
    if not pattern:reason='INITIAL_PATTERN'
    elif (m[br].c-m[br].o if long else m[br].o-m[br].c)<.8*mod._atr(m[:br]):reason='DISPLACEMENT'
    else:
     r=mod.evaluate(m[:j+1],*[list(filter(lambda b:b.t<=m[j].t,x)) for x in (m15,h1,h4)],asof=m[j].t,round_trip_cost_price=m[j].c*2*(FEE+EXEC),market_shock=shock(m,j))
     reason=r.get('reason',r['status'])
  counts['60'][reason]+=1
  if m[j].t>=START30:counts['30'][reason]+=1
  # Cost-only hypothetical for understanding, not an entry test
  ex=m[s].l if long else m[s].h
  risk=abs(m[j].c-(ex-(1 if long else -1)*.15*mod._atr(m[:j+1])))
  if risk>0:levels.append(m[j].c*2*(FEE+EXEC)/risk)
 return dict(symbol=sym,counts={k:dict(v) for k,v in counts.items()},median_hypothetical_cost_r=statistics.median(levels) if levels else None)
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  result=list(pool.map(diag,SYMS))
 pathlib.Path('diagnostics.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
