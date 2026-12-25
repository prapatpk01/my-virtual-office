"""V3.2 closed-bar staged confirmation. No orders, no future candles.

A stage is anchored to an actual prior structural event, not a checklist score.
It may confirm on either of the next two closed bars, provided the zone survives.
"""
from __future__ import annotations
import numpy as np


def _complete(row, keys):
    return not set(keys).intersection(row['missing'])


def stages(b, atr, fair, profile):
    from .sentinel_setup_diagnostics import bb_rows, ob_rows, fib_rows
    out = []
    for module, rows in zip(('BB_TRENDLINE','OB_STRUCTURE_VWAP','FIB_TRENDLINE_PROFILE'),
                            (bb_rows(b,atr),ob_rows(b,atr,fair),fib_rows(b,atr,profile))):
        x=b[-1]
        for r in rows:
            v=r['values']; sign=1 if r['side']=='LONG' else -1
            if module=='BB_TRENDLINE':
                required=('TRENDLINE','CROSS','CHASE_MAX1.25ATR') if r['setup']=='BREAKOUT' else ('TRENDLINE','TL_MAX0.65ATR','BAND_MAX0.35ATR')
                if not _complete(r,required): continue
                level=v['TL']; stop=min(x.low,level) if sign==1 else max(x.high,level)
                # No watch when the signal has already failed the anchor.
                if sign*(x.close-level)<-.1*atr: continue
            elif module=='OB_STRUCTURE_VWAP':
                if not _complete(r,('BOS','BODY_MIN0.45ATR','OB','OB_INTACT')): continue
                level=v['OBnear']; stop=v['OBfar']
                # A near but not yet touched OB can be watched, not confirmed
                # until an actual valid retest is observed.
                if v['OBgapATR'] is None or v['OBgapATR']>.75 or v['OBfarGapATR']<-.2: continue
            else:
                if not _complete(r,('IMPULSE_MIN1.8ATR','TRENDLINE','FIB_38.2-78.6','TL_MAX0.85ATR','VP_MAX0.75ATR')): continue
                level=v['TL']; stop=min(x.low,level) if sign==1 else max(x.high,level)
                if sign*(x.close-level)<-.1*atr: continue
            out.append(dict(module=module,side=r['side'].lower(),setup=r['setup'],level=level,stop=stop,
                            ts=x.timestamp,atr=atr,row=r,touched=('RETEST' not in r['missing'] if module=='OB_STRUCTURE_VWAP' else True)))
    return out


def stage_confirm(b, htf, atr, fair, profile):
    from .strategies.sentinel_structure_strategy import rejection, true_ranges, vwap, volume_profile
    from .strategies.sentinel_quant_strategy import TF
    x=b[-1]; current=stages(b,atr,fair,profile)
    # Compute only past closed bars. Preserve original zone and stop through
    # confirmation; an intervening break invalidates it permanently.
    confirmed={}; watches={}
    def retain_watch(s, missing):
        key=s['module']; row=s['row']
        w=dict(side=s['side'],setup=s['setup'],level=s['level'],stop=s['stop'],ts=s['ts'],
               missing=missing,passed=row['passed'],total=row['total'],values=row['values'])
        old=watches.get(key)
        if not old or (len(missing),-s['ts'])<(len(old['missing']),-old['ts']): watches[key]=w
    for s in current:
        if s['row']['missing']: retain_watch(s,s['row']['missing'])
    for age in (1,2):
        hist=b[:-age]; old_atr=float(np.mean(true_ranges(hist)[-15:-1]))
        if not np.isfinite(old_atr) or old_atr<=0 or true_ranges(hist)[-1]>3.5*old_atr: continue
        old_fair=vwap(hist[-48:-1]); old_profile=volume_profile(hist[-96:-1])
        for s in stages(hist,old_atr,old_fair,old_profile):
            # Already confirmed historical setups must not manufacture a new entry.
            if not s['row']['missing']: continue
            sign=1 if s['side']=='long' else -1; level=s['level']; stop=s['stop']; m=s['module']
            trail=b[-age:]; tol=.2*s['atr']
            if x.timestamp-s['ts']!=age*TF: continue
            if age==2 and rejection(b[-2],sign) and sign*(b[-2].close-level)>0 and sign*(b[-2].close-b[-3].close)>=.10*s['atr']:
                continue  # a prior confirmation is not a new stage
            if any(sign*((z.low if sign==1 else z.high)-stop)<-tol or sign*(z.close-stop)<0 for z in trail): continue
            # Do not restart the clock or chase far from the original zone.
            if sign*(x.close-level)>1.25*atr: continue
            missing=[]; extreme=x.low if sign==1 else x.high
            if m=='OB_STRUCTURE_VWAP':
                touched=s['touched'] or any(sign*((z.low if sign==1 else z.high)-level)<=.35*s['atr'] for z in trail)
                if not touched: missing.append('RETEST')
                if sign*(x.close-level)<=0: missing.append('RECLAIM')
                if fair is None or sign*(x.close-fair)<-.25*atr: missing.append('VWAP')
                score=.76+.06*(htf==s['side'])+.03*(fair is not None and sign*(x.close-fair)>0)
            elif m=='BB_TRENDLINE':
                mid=float(np.mean([z.close for z in b[-21:-1]]))
                if sign*(x.close-level)<=0: missing.append('RECLAIM')
                if s['setup']=='BREAKOUT' and sign*(x.close-mid)<=0: missing.append('BB_MID')
                if s['setup']=='REBOUND':
                    band=s['row']['values']['BBlower' if sign==1 else 'BBupper']
                    if sign*(x.close-band)<=0: missing.append('BB_BAND')
                score=(.72 if s['setup']=='BREAKOUT' else .73)+.06*(htf==s['side'])
            else:
                if sign*(x.close-level)<-.1*atr: missing.append('RECLAIM')
                score=.75+.06*(htf==s['side'])
            if not rejection(x,sign): missing.append('REJECTION')
            # A staggered setup is weaker than a same-bar confirmation. Demand
            # fresh follow-through and avoid taking it against the H1 trend.
            if htf not in (s['side'],'neutral'): missing.append('H1_CONTEXT')
            if sign*(x.close-b[-2].close)<.10*atr: missing.append('FOLLOW_THROUGH')
            if missing:
                if age<2: retain_watch(s,missing)
                continue
            if m not in confirmed:
                structural=min([stop]+[z.low for z in trail]) if sign==1 else max([stop]+[z.high for z in trail])
                confirmed[m]=dict(side=s['side'],stop=structural,score=score-.03,trigger=m+'_STAGED_CONFIRM',level=level,stage_age=age,stage_ts=s['ts'])
    return confirmed,watches
