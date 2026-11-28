from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI(title="FAIS Forex Intelligence", version="1.0.0",
 description="Research-only forex analysis sandbox. Synthetic data; no broker execution.")

def market():
    rng=np.random.default_rng(41); n=720
    shocks=rng.normal(0.000015,0.00042,n)
    close=1.085+np.cumsum(shocks+0.00012*np.sin(np.linspace(0,8*np.pi,n)))
    op=np.r_[close[0],close[:-1]]
    wick=rng.uniform(.00004,.00024,n)
    return pd.DataFrame({"open":op,"high":np.maximum(op,close)+wick,
      "low":np.minimum(op,close)-wick,"close":close,
      "timestamp":pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"),periods=n,freq="h")})

def analysis():
    d=market(); c=d.close
    ema20=c.ewm(span=20,adjust=False).mean(); ema50=c.ewm(span=50,adjust=False).mean()
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    rsi=float((100-100/(1+gain.iloc[-1]/max(loss.iloc[-1],1e-12))))
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    signal=macd.ewm(span=9,adjust=False).mean()
    gap=float((macd.iloc[-1]-signal.iloc[-1])/c.iloc[-1])
    egap=float(c.iloc[-1]/ema20.iloc[-1]-1)
    if egap>0 and gap>0 and 50<rsi<70: action,conf,reason="BUY",.55,"EMA trend and MACD momentum agree"
    elif egap<0 and gap<0 and 30<rsi<50: action,conf,reason="SELL",.55,"EMA trend and MACD momentum agree"
    else: action,conf,reason="HOLD",0.0,"Baseline conditions are not aligned"
    atr=float((d.high-d.low).rolling(14).mean().iloc[-1])
    regime="trend" if abs(egap)>.0015 else "range"
    if atr/c.iloc[-1] > ((d.high-d.low)/d.close).rolling(100).median().iloc[-1]: regime="high_volatility"
    return {"instrument":"EUR/USD (synthetic)","timeframe":"H1","bars":len(d),
      "latest":{"timestamp":d.timestamp.iloc[-1].isoformat(),"close":float(c.iloc[-1])},
      "closes":[float(x) for x in c.tail(180)],"signal":{"action":action,"confidence":conf,"regime":regime,"reason":reason},
      "regime":regime,"latest_features":{"rsi_14":rsi,"atr_14":atr,"ema_gap_20":egap,"macd_signal_gap":gap},
      "data_source":"deterministic synthetic demo data"}

@app.get("/",response_class=HTMLResponse)
def dashboard():
    return HTML

@app.get("/health")
def health():
    return {"status":"ok","mode":"paper","live_trading_enabled":False}

@app.get("/v1/demo/analyze")
def demo_analyze():
    return analysis()

@app.get("/v1/demo/backtest")
def demo_backtest():
    d=market(); c=d.close; eq=10000.; peak=eq; maxdd=0.; trades=[]; pos=None
    ema=c.ewm(span=20,adjust=False).mean(); macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    sig=macd.ewm(span=9,adjust=False).mean()
    for i in range(100,len(d)-1):
        if pos:
            hi,lo=float(d.high.iloc[i]),float(d.low.iloc[i])
            hit=(lo<=pos["stop"] if pos["side"]==1 else hi>=pos["stop"])
            target=(hi>=pos["target"] if pos["side"]==1 else lo<=pos["target"])
            if hit or target:
                px=pos["stop"] if hit else pos["target"]
                pnl=(px-pos["entry"])*pos["side"]*pos["units"]-pos["entry"]*pos["units"]*.00015
                eq+=pnl; trades.append(pnl); pos=None
        if not pos:
            side=1 if c.iloc[i]>ema.iloc[i] and macd.iloc[i]>sig.iloc[i] else (-1 if c.iloc[i]<ema.iloc[i] and macd.iloc[i]<sig.iloc[i] else 0)
            atr=float((d.high-d.low).rolling(14).mean().iloc[i])
            if side and atr>0:
                entry=float(d.open.iloc[i+1]); stop=entry-side*1.5*atr
                units=(eq*.005)/abs(entry-stop)
                pos={"side":side,"entry":entry,"stop":stop,"target":entry+side*3*atr,"units":units}
        peak=max(peak,eq); maxdd=max(maxdd,(peak-eq)/peak)
    net=(eq/10000)-1
    wins=sum(x>0 for x in trades)
    return {"metrics":{"trades":len(trades),"win_rate":wins/len(trades) if trades else 0,
      "net_return":net,"max_drawdown":maxdd,"profit_factor":sum(x for x in trades if x>0)/abs(sum(x for x in trades if x<0)) if any(x<0 for x in trades) else 0},
      "trades":[{"pnl":float(x)} for x in trades],"assumptions":{"fill":"next bar open","spread_and_slippage":"1.5 bps","risk_fraction":0.005}}

HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FAIS Forex Intelligence</title><style>
*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#edf4ff;font:15px system-ui}main{max-width:1100px;margin:auto;padding:30px 20px}.top{display:flex;justify-content:space-between;align-items:center;gap:20px}.brand{font-size:20px;font-weight:900;letter-spacing:2px}.badge{color:#63e2b6;border:1px solid #286454;border-radius:20px;padding:8px 12px;font-size:12px}.hero{margin:55px 0 25px}.hero small{color:#63e2b6;letter-spacing:3px}.hero h1{font-size:clamp(34px,6vw,58px);line-height:1.05;margin:12px 0}.muted{color:#91a2bb}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card{background:#121e30;border:1px solid #263750;border-radius:16px;padding:20px}.label{color:#91a2bb;font-size:12px}.value{font-size:25px;font-weight:800;margin-top:8px}.wide{display:grid;grid-template-columns:1.2fr .8fr;gap:14px;margin-top:14px}button{background:#54d7ae;border:0;padding:12px 17px;border-radius:9px;font-weight:800;cursor:pointer;margin:4px 8px 4px 0}.secondary{background:#23344d;color:white;border:1px solid #405574}canvas{width:100%;height:210px}.signal{font-size:28px;font-weight:900}.green{color:#54d7ae}.red{color:#ff7185}.warning{background:#302a1c;border:1px solid #66542e;color:#f1d69a;padding:13px;border-radius:10px;margin-top:18px;font-size:12px}.foot{text-align:center;color:#91a2bb;font-size:12px;margin:28px}@media(max-width:750px){.grid{grid-template-columns:repeat(2,1fr)}.wide{grid-template-columns:1fr}}@media(max-width:420px){.grid{grid-template-columns:1fr 1fr}.value{font-size:20px}}</style></head><body><main>
<header class="top"><div class="brand">FAIS <span class="green">/</span> INTELLIGENCE</div><div class="badge">● PAPER / RESEARCH MODE</div></header>
<section class="hero"><small>INTERACTIVE FOREX RESEARCH SANDBOX</small><h1>Market intelligence,<br>without the guesswork.</h1><p class="muted">Explore synthetic EUR/USD-style hourly data, technical indicators, baseline signals and a historical simulation. No broker connection. No real orders.</p><button onclick="load()">↻ Run analysis</button><button class="secondary" onclick="backtest()">Run backtest</button></section>
<section class="grid"><div class="card"><div class="label">DEMO INSTRUMENT</div><div class="value">EUR / USD</div><div class="muted">Synthetic · H1 · 720 bars</div></div><div class="card"><div class="label">LAST SYNTHETIC CLOSE</div><div class="value" id="price">—</div><div class="muted" id="time">Loading…</div></div><div class="card"><div class="label">MARKET REGIME</div><div class="value" id="regime">—</div><div class="muted">EMA / ATR classifier</div></div><div class="card"><div class="label">MODEL</div><div class="value">RULE BASELINE</div><div class="muted">Local ML roadmap</div></div></section>
<section class="wide"><div class="card"><h3>Price history · synthetic</h3><canvas id="chart"></canvas><div class="muted">Generated demonstration series, not a live market feed.</div></div><div class="card"><h3>Signal assessment</h3><div id="signal" class="signal">—</div><h2 id="confidence">—</h2><p id="reason" class="muted">Analysing…</p><div class="warning">Educational research only. Not investment advice or a recommendation to trade.</div></div></section>
<section class="wide"><div class="card"><h3>Backtest snapshot</h3><div class="grid" style="grid-template-columns:1fr 1fr"><div><div class="label">TRADES</div><div id="trades" class="value">—</div></div><div><div class="label">NET RETURN</div><div id="ret" class="value">—</div></div><div><div class="label">WIN RATE</div><div id="win" class="value">—</div></div><div><div class="label">MAX DRAWDOWN</div><div id="dd" class="value">—</div></div></div><p class="muted">Next-bar-open baseline fills; 0.5% risk per trade. Historical results do not predict future returns.</p></div><div class="card"><h3>Technical readings</h3><p class="muted">RSI (14) <b id="rsi">—</b></p><p class="muted">ATR (14) <b id="atr">—</b></p><p class="muted">EMA gap (20) <b id="ema">—</b></p><p class="muted">MACD gap <b id="macd">—</b></p></div></section>
<div class="foot">FAIS v1.0 · Research sandbox · Synthetic data · Live trading disabled</div></main><script>
const $=x=>document.getElementById(x);async function load(){let d=await(await fetch('/v1/demo/analyze')).json();$('price').textContent=d.latest.close.toFixed(5);$('time').textContent=new Date(d.latest.timestamp).toLocaleString();$('regime').textContent=d.regime.replace('_',' ');$('signal').textContent=d.signal.action;$('signal').className='signal '+(d.signal.action==='BUY'?'green':d.signal.action==='SELL'?'red':'');$('confidence').textContent=(d.signal.confidence*100).toFixed(0)+'% confidence';$('reason').textContent=d.signal.reason;$('rsi').textContent=d.latest_features.rsi_14.toFixed(2);$('atr').textContent=d.latest_features.atr_14.toFixed(5);$('ema').textContent=(d.latest_features.ema_gap_20*100).toFixed(3)+'%';$('macd').textContent=(d.latest_features.macd_signal_gap*100).toFixed(4)+'%';let c=$('chart'),ctx=c.getContext('2d'),w=c.clientWidth,h=210;c.width=w*devicePixelRatio;c.height=h*devicePixelRatio;ctx.scale(devicePixelRatio,devicePixelRatio);let a=d.closes,lo=Math.min(...a),hi=Math.max(...a);ctx.beginPath();a.forEach((v,i)=>{let x=i/(a.length-1)*w,y=h-10-(v-lo)/(hi-lo||1)*(h-20);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.strokeStyle='#54d7ae';ctx.lineWidth=2;ctx.stroke()}async function backtest(){let d=await(await fetch('/v1/demo/backtest')).json(),m=d.metrics;$('trades').textContent=m.trades;$('ret').textContent=(m.net_return*100).toFixed(2)+'%';$('win').textContent=(m.win_rate*100).toFixed(1)+'%';$('dd').textContent=(m.max_drawdown*100).toFixed(2)+'%'}load();backtest();</script></body></html>"""
