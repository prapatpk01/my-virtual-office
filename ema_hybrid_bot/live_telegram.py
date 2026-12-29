"""EMA LIVE-only Telegram alerts and read-only commands.
Uses existing service credentials, never prints tokens. Reports use read-only snapshots/history.
"""
from __future__ import annotations
import asyncio
import logging
import os
import time
from decimal import Decimal
import aiohttp
from telegram_poll_monitor import TelegramPollMonitor
from bitget_live import pilot_used
from live_stats import LiveStats, render as render_stats
from bitget_real_history import chunks
from live_entry_fills import entry_display

LOG=logging.getLogger('ema_live_telegram')

def money(x):
    try:
        v=Decimal(str(x))
        return f'{v:,.2f} USDT' if v.is_finite() else 'N/A'
    except (ValueError,ArithmeticError,TypeError):return 'N/A'

class LiveTelegram:
    def __init__(self,ledger,mode,env=os.environ,session_factory=aiohttp.ClientSession,exchange=None):
        self.ledger=ledger;self.mode=mode
        self.stats=LiveStats(ledger,exchange)
        self.token=env.get('TELEGRAM_BOT_TOKEN','').strip()
        self.chat_id=env.get('TELEGRAM_CHAT_ID','').strip()
        self._poll_locks={}
        self.session_factory=session_factory
        self.poll=TelegramPollMonitor(self,session_factory=session_factory)
        self.queue=asyncio.Queue(maxsize=64)
        self.chart_queue=asyncio.Queue(maxsize=12)
        self.tasks=[];self.snapshot=None;self.readiness=None
        self.snapshot_at=0.;self.started_at=time.time()
        self.started_notice=False;self.stats_checked=False;self.last_error=None
        self.last_error_at=0.;self.last_send_ok=False

    @property
    def enabled(self):return bool(self.token and self.chat_id)

    def start(self):
        if not self.enabled:
            LOG.warning('[EMA LIVE TG] DISABLED missing token/chat configuration');return
        self.tasks=[asyncio.create_task(self.sender()),asyncio.create_task(self.commands()),asyncio.create_task(self.chart_sender())]
        LOG.info('[EMA LIVE TG] workers started')

    async def close(self):
        for t in self.tasks:t.cancel()
        if self.tasks:await asyncio.gather(*self.tasks,return_exceptions=True)
        self.tasks=[]
        await self.stats.close()

    def notify(self,text):
        if not self.enabled:return
        try:self.queue.put_nowait(str(text)[:3900])
        except asyncio.QueueFull:LOG.warning('[EMA LIVE TG] notification queue full')

    def notify_chart(self,frame,symbol,pos,event,tf,exit_price=None):
        # A separate bounded queue: rendering/network never block order handling
        # or the ordinary text-alert sender. No exchange calls from this worker.
        if not self.enabled:return
        try:
            report=dict(pos,entry_fill_metadata=dict(pos.get('entry_fill_metadata') or {}))
            if event=='CANDIDATE VOTE' and self.chart_queue.qsize()>=9:
                LOG.warning('[EMA LIVE TG] reserving chart capacity for fills')
                return
            self.chart_queue.put_nowait((frame.copy(),symbol,report,event,tf,exit_price))
        except Exception as exc:
            LOG.warning('[EMA LIVE TG] CHART QUEUE SKIP %s',type(exc).__name__)
            if pos.get('vote_text'):
                from live_trade_chart import caption
                self.notify(caption(symbol,pos,event,tf,exit_price))

    async def chart_sender(self):
        from live_trade_chart import render,caption
        while True:
            args=await self.chart_queue.get()
            text=None
            try:
                text=caption(*args[1:])
                png=await asyncio.to_thread(render,*args)
                form=aiohttp.FormData()
                form.add_field('chat_id',self.chat_id)
                form.add_field('caption',text[:1024])
                form.add_field('photo',png,filename='ema_live_chart.png',content_type='image/png')
                async with self.session_factory() as session:
                    async with session.post(f'https://api.telegram.org/bot{self.token}/sendPhoto',
                                            data=form,timeout=aiohttp.ClientTimeout(total=12)) as response:
                        if response.status!=200 or (await response.json()).get('ok') is not True:
                            raise RuntimeError('photo not accepted')
                LOG.info('[EMA LIVE TG] CHART SEND OK %s %s',args[1],args[3])
            except asyncio.CancelledError:raise
            except Exception as exc:
                LOG.warning('[EMA LIVE TG] CHART SEND FAILED %s %s',args[3],type(exc).__name__)
                if text and args[2].get('vote_text'):
                    self.notify(text+'\n⚠️ ส่งกราฟไม่สำเร็จ')
            finally:self.chart_queue.task_done()

    async def send(self,text):
        try:
            async with self.session_factory() as session:
                async with session.post(f'https://api.telegram.org/bot{self.token}/sendMessage',
                         json={'chat_id':self.chat_id,'text':str(text)[:3900]},
                         timeout=aiohttp.ClientTimeout(total=12)) as r:
                    if r.status!=200:
                        LOG.warning('[EMA LIVE TG] SEND FAILED HTTP_%s',r.status)
                        return False
                    data=await r.json()
                    if not isinstance(data,dict) or data.get('ok') is not True:
                        LOG.warning('[EMA LIVE TG] SEND FAILED invalid response');return False
                    LOG.info('[EMA LIVE TG] SEND OK (Telegram accepted message)')
                    return True
        except asyncio.CancelledError:raise
        except Exception as exc:
            LOG.warning('[EMA LIVE TG] SEND FAILED %s',type(exc).__name__);return False

    async def sender(self):
        while True:
            text=await self.queue.get()
            try:self.last_send_ok=await self.send(text)
            finally:self.queue.task_done()

    def update(self,snap,readiness=None):
        self.snapshot=snap;self.snapshot_at=time.monotonic()
        try:
            self.stats.update(snap)
            if not self.stats_checked:
                rendered=self.report('/stats')
                LOG.info('[EMA LIVE STATS] startup render PASS | chars=%d | opens=%d closes=%d',len(rendered),len(snap.get('positions',[])),len(self.ledger.data.get('closed',[])))
                self.stats_checked=True
        except Exception as exc:LOG.warning('[EMA LIVE STATS] update unavailable: %s',type(exc).__name__)
        if readiness is not None:
            old=self.readiness
            self.readiness=readiness
            if not self.started_notice:
                self.notify('🤖 EMA HYBRID — ONLINE\n'+self.report('/status')+'\nTelegram connected • /help')
                self.started_notice=True
            elif old and old.get('readiness_ok')!=readiness.get('readiness_ok'):
                self.notify('⚠️ EMA HYBRID — readiness changed\n'+self.report('/status'))

    def error(self,kind):
        now=time.monotonic()
        if kind!=self.last_error or now-self.last_error_at>=900:
            self.notify(f'⚠️ EMA HYBRID — {self.mode}\nRuntime warning: {kind}\nCheck /status and Railway logs. No blind retry.')
            self.last_error=kind;self.last_error_at=now

    def report(self,cmd):
        mode=self.mode
        snap=self.snapshot
        state=self.ledger.data
        prefix=f'EMA HYBRID — {mode}'
        if cmd in ('/help','/start'):
            return prefix+'\n/status • /mode • /livecheck\n/balance • /positions • /stats • /statsdetail\nRead-only commands; cannot place orders or reset data.'
        if snap is None:
            return prefix+'\nBitget snapshot not yet available.'
        age=int(time.monotonic()-self.snapshot_at)
        stale=f'\nBitget snapshot age: {age}s'+(' (STALE)' if age>150 else '')
        if cmd=='/balance':
            b=snap['balance']
            return prefix+'\nEquity: '+money(b.get('equity'))+'\nAvailable (cross): '+money(b.get('cross_available'))+'\nUsed margin: '+money(b.get('margin_used'))+'\nuPnL: '+money(b.get('unrealized'))+stale
        if cmd=='/positions':
            rows=snap['positions']
            result=[prefix,f'Exchange positions: {len(rows)}']
            for r in rows:
                owned=next((p for p in state.get('positions',{}).values() if p.get('market')==r.get('symbol') and p.get('side')==r.get('holdSide')),None)
                entry,source=entry_display(owned,r.get('openPriceAvg'))
                result.append(f"{r.get('symbol','?')} {str(r.get('holdSide') or '?').upper()} | qty {r.get('total','?')} | entry {entry} | {source}")
            if not rows:result.append('None')
            return '\n'.join(result)+stale
        if cmd in ('/stats','/statsdetail'):
            return render_stats(snap,state,self.stats.report,mode,age,detail=cmd=='/statsdetail')
        r=self.readiness or {}
        status='PASS' if r.get('readiness_ok') else 'BLOCK / not yet verified'
        result=[prefix,'Bitget API: connected',f'Read-only preflight: {status}',
                f"Open positions: {len(snap['positions'])} | Pending orders: {len(snap['orders'])}",
                f"Pending mutation: {'YES' if state.get('pending') else 'NO'}",
                f"Pilot attempts used: {', '.join(sorted(pilot_used(state))) or 'None'}",
                f"Telegram polling: {self.poll.status()}"]
        if state.get('pilot_halted'):
            result.append('ENTRY LOCKED — emergency review required')
        elif state.get('reviewed_xau_exit'):
            result.append('XAU fresh pilot attempt: ' + ('USED' if state.get('xau_reentry_used') else 'AVAILABLE subject to checks'))
        for s,x in r.get('symbols',{}).items():
            result.append(f"{s.split('/')[0]}: x{x.get('leverage','?')} | {'OK' if x.get('ready') else 'BLOCK'}")
        result.append(f"Runtime configuration: {r.get('runtime_config','N/A')}")
        xau=r.get('xau_probe') or {}
        if xau:result.append(f"XAU: x{xau.get('leverage','?')} | {'READ-ONLY READY' if xau.get('ready') else 'READ-ONLY BLOCK'} | max x{xau.get('max_leverage','?')}")
        if 'STANDBY' in mode:result.append('No real orders will be sent in standby.')
        return '\n'.join(result)+stale

    def process_update(self,update):
        msg=update.get('message') or {}
        if not isinstance(msg,dict):return
        chat=msg.get('chat') or {}
        if not isinstance(chat,dict) or str(chat.get('id',''))!=self.chat_id:return
        if not isinstance(msg.get('date'),(int,float)) or msg['date']<self.started_at-120:return
        txt=str(msg.get('text','')).strip()
        if not txt.startswith('/'):return
        cmd=txt.split()[0].split('@')[0].lower()
        allowed={'/start','/help','/status','/mode','/livecheck','/balance','/positions','/stats','/statsdetail'}
        if cmd in allowed:
            try:
                for part in chunks(self.report(cmd)):self.notify(part)
            except Exception as exc:
                LOG.warning('[EMA LIVE TG] report unavailable: %s',type(exc).__name__)
                self.notify('Report unavailable; check Railway logs.')
        else:self.notify('EMA Hybrid LIVE: read-only commands only. Use /help.')

    async def commands(self):
        offset=0;reported=False
        while True:
            updates=await self.poll.get_updates(offset)
            if not reported and self.poll.last_ok is not None:
                LOG.info('[EMA LIVE TG] POLL CONNECTED (Telegram accepted getUpdates)');reported=True
            for update in updates:
                if not isinstance(update,dict):continue
                i=update.get('update_id')
                if isinstance(i,int):offset=max(offset,i+1)
                self.process_update(update)
            if not updates:await asyncio.sleep(.1)
