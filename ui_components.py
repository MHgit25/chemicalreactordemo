"""
Presentation layer for the Batch Reactor Lab.

Nothing in this module performs numerical integration. It only provides:
  - the global CSS theme,
  - small HTML helpers (KPI cards, callouts, stability strip),
  - the self-contained animated reactor widget (HTML/Canvas/JS) that replays
    concentration data produced by solvers.py.
"""

from __future__ import annotations

import json
import math
from typing import Dict, Iterable, List, Optional

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
COL = {
    "ink": "#0A0F1F",
    "panel": "#111936",
    "line": "#222D56",
    "text": "#E6EBF7",
    "muted": "#8A96BC",
    "reactant": "#D96BFF",
    "product": "#2FE0C8",
}

METHOD_COLORS = {
    "Analytical": "#E6EBF7",
    "Euler": "#FF6B8B",
    "Heun": "#FFB84D",
    "RK4": "#5AA9FF",
    "SciPy (RK45)": "#46E0A0",
}

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, label, button, input, textarea {
    font-family: 'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
    background:
        radial-gradient(1100px 560px at 88% -8%, rgba(217,107,255,.11), transparent 60%),
        radial-gradient(900px 520px at -8% 6%, rgba(47,224,200,.09), transparent 60%),
        #0A0F1F;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1420px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: #0C1230;
    border-right: 1px solid #222D56;
}
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.side-title {
    font-family: 'Sora', 'DM Sans', sans-serif; font-weight: 600; font-size: 1.15rem;
    margin: .2rem 0 .1rem 0; color: #E6EBF7;
}
.side-sub { color: #8A96BC; font-size: .85rem; margin-bottom: .6rem; }
.side-group {
    font-family: 'Sora', 'DM Sans', sans-serif; font-weight: 600; font-size: .95rem;
    margin: 1.1rem 0 .2rem 0; padding-top: .9rem; border-top: 1px solid #222D56; color: #E6EBF7;
}

/* ---------- headings ---------- */
h1, h2, h3, h4 { font-family: 'Sora', 'DM Sans', sans-serif !important; letter-spacing: -0.01em; }
.hero-title {
    font-family: 'Sora', 'DM Sans', sans-serif; font-weight: 700;
    font-size: clamp(2rem, 3.6vw, 3rem); line-height: 1.05; margin: 0; color: #E6EBF7;
}
.hero-sub { color: #8A96BC; font-size: 1.05rem; margin: .55rem 0 1.2rem 0; max-width: 62ch; line-height: 1.5; }
.hero-sub b.a { color: #D96BFF; font-weight: 600; }
.hero-sub b.b { color: #2FE0C8; font-weight: 600; }
.chart-title {
    font-family: 'Sora', 'DM Sans', sans-serif; font-weight: 600; font-size: 1.02rem;
    margin: .9rem 0 -.2rem 0; color: #E6EBF7;
}
.chart-note { color: #8A96BC; font-size: .88rem; margin: 0 0 .2rem 0; max-width: 90ch; line-height: 1.5; }

/* ---------- KPI cards ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 1rem 0 .8rem 0; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi {
    background: #111936; border: 1px solid #222D56; border-radius: 14px; padding: 14px 16px 13px 16px;
    position: relative; overflow: hidden; transition: border-color .2s ease, transform .2s ease;
}
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent, #5AA9FF); }
.kpi:hover { border-color: var(--accent, #5AA9FF); }
.kpi-label { color: #8A96BC; font-size: .86rem; }
.kpi-value { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 1.45rem; margin-top: 4px; color: #E6EBF7; }
.kpi-sub { color: #8A96BC; font-size: .8rem; margin-top: 2px; }

/* ---------- stability strip ---------- */
.stab { background: #111936; border: 1px solid #222D56; border-radius: 14px; padding: 12px 16px 16px 16px; margin-bottom: 1rem; }
.stab-head { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: .9rem; color: #E6EBF7; }
.stab-head .mono { font-family: 'JetBrains Mono', ui-monospace, monospace; color: #8A96BC; font-size: .8rem; }
.track { position: relative; height: 10px; border-radius: 999px; background: #0A0F1F; margin-top: 14px; overflow: visible; display: flex; }
.track .z { height: 100%; }
.track .z.ok { background: rgba(47,224,200,.55); border-radius: 999px 0 0 999px; }
.track .z.warn { background: rgba(255,184,77,.60); }
.track .z.bad { background: rgba(255,107,139,.55); border-radius: 0 999px 999px 0; flex: 1; }
.track .dot {
    position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; transform: translate(-50%, -50%);
    background: #E6EBF7; border: 3px solid var(--dot, #2FE0C8); box-shadow: 0 0 0 4px rgba(10,15,31,.9), 0 0 16px var(--dot, #2FE0C8);
    transition: left .45s cubic-bezier(.2,.8,.2,1);
}
.track .tick { position: absolute; top: 14px; font-size: .72rem; color: #8A96BC; transform: translateX(-50%); white-space: nowrap; }

/* ---------- callouts ---------- */
.callout { border-radius: 12px; padding: 12px 16px; margin: .5rem 0 1rem 0; border: 1px solid; line-height: 1.5; font-size: .95rem; }
.callout.warn { background: rgba(255,107,139,.09); border-color: rgba(255,107,139,.45); color: #FFD3DC; }
.callout.info { background: rgba(90,169,255,.09); border-color: rgba(90,169,255,.40); color: #D3E6FF; }
.callout.good { background: rgba(47,224,200,.08); border-color: rgba(47,224,200,.40); color: #CFFAF2; }
.callout b { color: #fff; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid #222D56; }
.stTabs [data-baseweb="tab"] {
    height: 46px; padding: 0 18px; border-radius: 10px 10px 0 0; color: #8A96BC; font-weight: 500;
    transition: color .2s ease, background .2s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: #E6EBF7; background: rgba(90,169,255,.07); }
.stTabs [aria-selected="true"] { color: #E6EBF7 !important; background: rgba(90,169,255,.10); }
.stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #D96BFF, #2FE0C8) !important; height: 3px !important; }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border: 1px solid #222D56; background: #111936; color: #E6EBF7; border-radius: 10px;
    transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #5AA9FF; box-shadow: 0 0 0 3px rgba(90,169,255,.15); color: #fff;
}
.stButton > button:active, .stDownloadButton > button:active { transform: scale(.98); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 2px solid #5AA9FF; outline-offset: 2px; }

/* ---------- misc ---------- */
[data-testid="stMetric"] { background: #111936; border: 1px solid #222D56; border-radius: 14px; padding: 12px 16px; }
[data-testid="stMetricLabel"] { color: #8A96BC; }
[data-testid="stDataFrame"] { border: 1px solid #222D56; border-radius: 12px; overflow: hidden; }
details { border-color: #222D56 !important; }
hr { border-color: #222D56; }
@media (prefers-reduced-motion: reduce) {
    .track .dot, .kpi, .stButton > button { transition: none; }
}
</style>
"""

# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------


def hero_header() -> str:
    return (
        '<h1 class="hero-title">Batch reactor lab</h1>'
        '<p class="hero-sub">Watch reactant <b class="a">A</b> turn into product <b class="b">B</b>, '
        "then see how Euler, Heun and RK4 hold up against the exact solution.</p>"
    )


def kpi(label: str, value: str, sub: str = "", accent: str = "#5AA9FF") -> str:
    return (
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def kpi_grid(cards: Iterable[str]) -> str:
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


def callout(kind: str, html: str) -> str:
    return f'<div class="callout {kind}">{html}</div>'


def stability_strip(stab: float, order: int, euler_limit: float = 2.0, rk4_limit: float = 2.785) -> str:
    """HTML strip showing k*dt against the linear stability limits."""
    if not math.isfinite(stab):
        stab_plot = 1e9
    else:
        stab_plot = stab
    scale = max(4.0, min(stab_plot * 1.15, 12.0))
    pos = min(max(stab_plot / scale, 0.0), 1.0) * 100.0
    w_ok = euler_limit / scale * 100.0
    w_warn = (rk4_limit - euler_limit) / scale * 100.0
    if stab_plot < euler_limit:
        dot_color, verdict = "#2FE0C8", "All three methods are inside their stability limits."
    elif stab_plot < rk4_limit:
        dot_color, verdict = "#FFB84D", "Euler and Heun are unstable here. RK4 still holds."
    else:
        dot_color, verdict = "#FF6B8B", "All three methods are outside their stability limits."
    label = "kΔt" if order == 1 else "k·C₀·Δt (linearised)"
    stab_txt = f"{stab:.3g}" if math.isfinite(stab) else "∞"
    t_ok = euler_limit / scale * 100.0
    t_rk = rk4_limit / scale * 100.0
    return (
        '<div class="stab">'
        '<div class="stab-head">'
        f"<span><b>Stability headroom.</b> {verdict}</span>"
        f'<span class="mono">{label} = {stab_txt} · Euler/Heun limit {euler_limit:.2f} · RK4 limit {rk4_limit:.2f}</span>'
        "</div>"
        '<div class="track">'
        f'<div class="z ok" style="width:{w_ok:.2f}%"></div>'
        f'<div class="z warn" style="width:{w_warn:.2f}%"></div>'
        '<div class="z bad"></div>'
        f'<div class="dot" style="left:{pos:.2f}%;--dot:{dot_color}"></div>'
        f'<div class="tick" style="left:{t_ok:.2f}%">2.00</div>'
        f'<div class="tick" style="left:{t_rk:.2f}%;margin-top:0;transform:translateX(-10%)">2.79</div>'
        "</div><div style=\"height:14px\"></div></div>"
    )


# ---------------------------------------------------------------------------
# Animated reactor widget
# ---------------------------------------------------------------------------


def _clean_series(values: Iterable[float], c0: float) -> List[Optional[float]]:
    """JSON-safe list: non-finite or runaway values become null (shown as 'diverged')."""
    limit = 1e3 * max(c0, 1.0)
    out: List[Optional[float]] = []
    for v in values:
        fv = float(v)
        out.append(fv if (math.isfinite(fv) and abs(fv) <= limit) else None)
    return out


def hero_payload(
    t: Iterable[float],
    dt: float,
    c0: float,
    k_eff: float,
    order: int,
    temperature_k: float,
    series: Dict[str, Iterable[float]],
    start: str = "RK4",
) -> Dict[str, object]:
    t_list = [float(x) for x in t]
    return {
        "t": t_list,
        "tf": t_list[-1],
        "dt": float(dt),
        "c0": float(c0),
        "k": float(k_eff),
        "order": int(order),
        "T": float(temperature_k),
        "series": {name: _clean_series(vals, c0) for name, vals in series.items()},
        "start": start,
    }


HERO_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
:root{--panel:#111936;--line:#222D56;--text:#E6EBF7;--muted:#8A96BC;--react:#D96BFF;--prod:#2FE0C8}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;color:var(--text);font-family:'DM Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
.wrap{display:flex;gap:16px;flex-wrap:wrap;align-items:stretch;padding:2px}
.vessel{flex:0 0 340px;height:430px;background:linear-gradient(180deg,#0F1736,#0B1128);border:1px solid var(--line);border-radius:18px;overflow:hidden}
.vessel canvas{width:340px;height:430px;display:block}
.side{flex:1 1 400px;min-width:0;height:430px;display:flex;flex-direction:column;gap:12px}
.readouts{display:grid;grid-template-columns:repeat(auto-fit,minmax(92px,1fr));gap:8px}
.ro{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:9px 12px;min-width:0}
.ro .l{font-size:12px;color:var(--muted)}
.ro .v{font-family:'JetBrains Mono',ui-monospace,monospace;font-size:17px;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ro .u{font-size:11px;color:var(--muted);margin-top:1px}
.plotbox{flex:1 1 auto;min-height:130px;background:var(--panel);border:1px solid var(--line);border-radius:14px;position:relative;overflow:hidden}
.plotbox canvas{position:absolute;left:0;top:0;width:100%;height:100%;cursor:ew-resize;touch-action:none}
.controls{display:flex;flex-direction:column;gap:10px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:10px 12px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button{font:inherit;color:var(--text);cursor:pointer}
button.play{width:84px;height:34px;border-radius:10px;border:1px solid var(--line);background:#0A0F1F;font-weight:600;transition:border-color .15s,box-shadow .15s}
button.play:hover{border-color:#5AA9FF;box-shadow:0 0 0 3px rgba(90,169,255,.15)}
button:focus-visible{outline:2px solid #5AA9FF;outline-offset:2px}
input[type=range]{flex:1 1 180px;min-width:120px;accent-color:#5AA9FF;height:28px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:transparent;color:var(--muted);border-radius:999px;padding:4px 12px;font-size:13px;transition:color .15s,border-color .15s}
.chip:hover{color:var(--text)}
.chip.on{color:var(--text);border-color:var(--c);box-shadow:inset 0 0 0 1px var(--c)}
.lbl{font-size:12px;color:var(--muted);min-width:46px}
.badge{display:none;font-size:12px;color:#FFD3DC;background:rgba(255,107,139,.14);border:1px solid rgba(255,107,139,.45);border-radius:999px;padding:3px 10px}
@media (max-width:760px){.vessel{flex:1 1 100%}.vessel canvas{margin:0 auto}}
</style>
</head>
<body>
<div class="wrap">
  <div class="vessel"><canvas id="cv" aria-label="Animated batch reactor showing reactant and product molecules"></canvas></div>
  <div class="side">
    <div class="readouts">
      <div class="ro"><div class="l">Time</div><div class="v" id="r_t">0</div><div class="u">s</div></div>
      <div class="ro"><div class="l">Concentration</div><div class="v" id="r_c">0</div><div class="u">mol/L</div></div>
      <div class="ro"><div class="l">Conversion</div><div class="v" id="r_x">0</div><div class="u">%</div></div>
      <div class="ro"><div class="l">Rate −r_A</div><div class="v" id="r_r">0</div><div class="u">mol/(L·s)</div></div>
      <div class="ro"><div class="l">Error vs exact</div><div class="v" id="r_e">0</div><div class="u">mol/L</div></div>
    </div>
    <div class="plotbox" id="pb"><canvas id="cp" aria-label="Concentration versus time. Click or drag to scrub."></canvas></div>
    <div class="controls">
      <div class="row">
        <button class="play" id="play">Pause</button>
        <input type="range" id="scrub" min="0" max="1000" value="0" aria-label="Time scrubber">
        <span class="badge" id="badge">diverged</span>
      </div>
      <div class="row">
        <span class="lbl">Method</span><div class="chips" id="mchips"></div>
        <span class="lbl" style="margin-left:8px">Speed</span><div class="chips" id="schips"></div>
      </div>
    </div>
  </div>
</div>
<script>
(function(){
"use strict";
const D = __DATA__;
const COLORS = {Exact:'#E6EBF7', Euler:'#FF6B8B', Heun:'#FFB84D', RK4:'#5AA9FF'};
const REACT=[217,107,255], PROD=[47,224,200];
const N = D.t.length, TF = D.tf;
const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

let method = D.series[D.start] ? D.start : 'Exact';
let tNow = 0, playing = !reduce, speed = 1, last = null, stir = 0, fracNow = 1;
const BASE_SECONDS = 10;           // 1x speed plays the full run in about 10 s

const $ = id => document.getElementById(id);
const clamp = (v,a,b) => Math.min(Math.max(v,a),b);
const lerp = (a,b,t) => a+(b-a)*t;
const mix = (A,B,t) => [lerp(A[0],B[0],t), lerp(A[1],B[1],t), lerp(A[2],B[2],t)];
const rgba = (c,a) => 'rgba('+Math.round(c[0])+','+Math.round(c[1])+','+Math.round(c[2])+','+a+')';

function sample(name, t){
  const arr = D.series[name];
  if(!arr) return null;
  const x = t / D.dt;
  let i = Math.floor(x);
  if(i > N-2) i = N-2;
  if(i < 0) i = 0;
  const f = clamp(x - i, 0, 1);
  const a = arr[i], b = arr[i+1];
  if(a === null || b === null) return null;
  return a + (b - a) * f;
}
function rateOf(c){ return D.k * Math.pow(Math.max(c,0), D.order); }

// ---------- canvases ----------
function fit(canvas, w, h){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(w*dpr));
  canvas.height = Math.max(1, Math.round(h*dpr));
  const c = canvas.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);
  return c;
}
const cv = $('cv'), cp = $('cp'), pb = $('pb');
const V = fit(cv, 340, 430);
let P = null, PW = 0, PH = 0;
function resizePlot(){
  const r = pb.getBoundingClientRect();
  PW = Math.max(100, r.width); PH = Math.max(80, r.height);
  P = fit(cp, PW, PH);
}
resizePlot();
if(window.ResizeObserver){ new ResizeObserver(resizePlot).observe(pb); }
else { window.addEventListener('resize', resizePlot); }

// ---------- vessel geometry ----------
const bx=44, bw=196, by=70, bh=300, br=34, ly=by+70;
const lx0=bx+10, lx1=bx+bw-10, ly0=ly+8, ly1=by+bh-10;
const NP = 150;
const parts = [];
(function init(){
  const order = Array.from({length:NP}, (_,i)=>i);
  for(let i=NP-1;i>0;i--){ const j=Math.floor(Math.random()*(i+1)); const t=order[i]; order[i]=order[j]; order[j]=t; }
  for(let i=0;i<NP;i++){
    parts.push({x:lx0+Math.random()*(lx1-lx0), y:ly0+Math.random()*(ly1-ly0),
                vx:(Math.random()-.5)*30, vy:(Math.random()-.5)*30,
                u:(order[i]+.5)/NP, react:true, flash:0});
  }
})();
const bubbles = [];
for(let i=0;i<16;i++){ bubbles.push({x:bx+14+Math.random()*(bw-28), y:ly+Math.random()*(by+bh-ly), r:1.5+Math.random()*3, ph:Math.random()*6.28}); }

function vesselPath(ctx, close){
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(bx, by+bh-br);
  ctx.arcTo(bx, by+bh, bx+br, by+bh, br);
  ctx.lineTo(bx+bw-br, by+bh);
  ctx.arcTo(bx+bw, by+bh, bx+bw, by+bh-br, br);
  ctx.lineTo(bx+bw, by);
  if(close) ctx.closePath();
}
function tempColor(T){
  const f = clamp((T-250)/200, 0, 1);
  const stops = [[90,169,255],[47,224,200],[255,184,77],[255,92,122]];
  const s = f*(stops.length-1), i = Math.min(Math.floor(s), stops.length-2);
  return mix(stops[i], stops[i+1], s-i);
}

function drawVessel(ds){
  const ctx = V, W = 340, H = 430;
  ctx.clearRect(0,0,W,H);
  const tc = tempColor(D.T);
  const frac = fracNow, X = 1 - frac;
  const liq = mix(REACT, PROD, X);
  const motion = reduce ? .25 : 1;

  // jacket glow
  ctx.save();
  ctx.shadowColor = rgba(tc,.55); ctx.shadowBlur = 26;
  ctx.strokeStyle = rgba(tc,.55); ctx.lineWidth = 3;
  vesselPath(ctx,false); ctx.stroke();
  ctx.restore();

  // interior
  ctx.save();
  vesselPath(ctx,true); ctx.fillStyle = '#0A1030'; ctx.fill(); ctx.clip();

  // liquid
  const g = ctx.createLinearGradient(0,ly,0,by+bh);
  g.addColorStop(0, rgba(liq,.26)); g.addColorStop(1, rgba(liq,.46));
  ctx.fillStyle = g; ctx.fillRect(bx, ly, bw, bh);
  // surface wave
  ctx.beginPath();
  ctx.moveTo(bx, ly);
  for(let x=0;x<=bw;x+=6){ ctx.lineTo(bx+x, ly + Math.sin(x/16 + stir*1.7)*1.8); }
  ctx.strokeStyle = rgba(liq,.9); ctx.lineWidth = 1.6; ctx.stroke();

  // bubbles
  const rise = (22 + clamp((D.T-250)/200,0,1)*90) * motion;
  ctx.fillStyle = 'rgba(230,235,247,.20)';
  for(const b of bubbles){
    b.y -= rise*ds; b.ph += ds*2;
    if(b.y < ly+6){ b.y = by+bh-8; b.x = bx+14+Math.random()*(bw-28); }
    ctx.beginPath(); ctx.arc(b.x+Math.sin(b.ph)*3, b.y, b.r, 0, 6.2832); ctx.fill();
  }

  // molecules
  const sc = (.55 + Math.sqrt(D.T/298.15)*.75) * motion;
  let nR = 0;
  for(const p of parts){
    p.vx += (Math.random()-.5)*520*ds*sc; p.vy += (Math.random()-.5)*520*ds*sc;
    const vmax = 46*sc;
    p.vx = clamp(p.vx,-vmax,vmax); p.vy = clamp(p.vy,-vmax,vmax);
    p.x += p.vx*ds; p.y += p.vy*ds;
    if(p.x<lx0){p.x=lx0;p.vx=Math.abs(p.vx);} if(p.x>lx1){p.x=lx1;p.vx=-Math.abs(p.vx);}
    if(p.y<ly0){p.y=ly0;p.vy=Math.abs(p.vy);} if(p.y>ly1){p.y=ly1;p.vy=-Math.abs(p.vy);}
    const isR = p.u < frac;
    if(p.react && !isR){ p.flash = 1; }
    p.react = isR;
    if(isR) nR++;
    if(p.flash > 0){
      ctx.fillStyle = 'rgba(255,255,255,'+(p.flash*.5)+')';
      ctx.beginPath(); ctx.arc(p.x,p.y,3.4+p.flash*9,0,6.2832); ctx.fill();
      p.flash = Math.max(0, p.flash - ds*2.2);
    }
    ctx.fillStyle = isR ? 'rgb(217,107,255)' : 'rgb(47,224,200)';
    ctx.beginPath(); ctx.arc(p.x,p.y,isR?3.6:3.0,0,6.2832); ctx.fill();
  }
  ctx.restore();

  // lid + stirrer
  ctx.fillStyle = '#26356C';
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(bx-8, by-8, bw+16, 10, 5) : ctx.rect(bx-8, by-8, bw+16, 10); ctx.fill();
  const cx = bx + bw/2;
  ctx.fillStyle = '#1B2753'; ctx.strokeStyle = '#3A4A86'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.rect(cx-22, by-52, 44, 36); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#8A96BC'; ctx.fillRect(cx-3, by-16, 6, by+bh-52-(by-16));
  stir += ds * 3.2 * motion;
  const bl = 52*Math.abs(Math.cos(stir)) + 6, bl2 = 52*Math.abs(Math.sin(stir)) + 6, yb = by+bh-52;
  ctx.fillStyle = '#B8C3E6';
  ctx.fillRect(cx-bl/2, yb-3, bl, 6);
  ctx.fillStyle = '#7F8CB8';
  ctx.fillRect(cx-bl2/2, yb-24, bl2, 5);

  // outline
  ctx.strokeStyle = '#4A5CA3'; ctx.lineWidth = 2.2;
  vesselPath(ctx,false); ctx.stroke();

  // thermometer
  const tx = 292, ty0 = 96, ty1 = 338;
  const tf = clamp((D.T-250)/200,0,1);
  ctx.strokeStyle = '#4A5CA3'; ctx.lineWidth = 2; ctx.fillStyle = '#0A1030';
  ctx.beginPath(); ctx.roundRect ? ctx.roundRect(tx-7, ty0, 14, ty1-ty0, 7) : ctx.rect(tx-7, ty0, 14, ty1-ty0); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.arc(tx, ty1+10, 14, 0, 6.2832); ctx.fill(); ctx.stroke();
  ctx.fillStyle = rgba(tc,1);
  const hgt = (ty1-ty0-6)*tf;
  ctx.fillRect(tx-3, ty1-hgt, 6, hgt+4);
  ctx.beginPath(); ctx.arc(tx, ty1+10, 10, 0, 6.2832); ctx.fill();
  ctx.fillStyle = '#8A96BC'; ctx.font = '11px DM Sans, system-ui, sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('450 K', tx, ty0-8);
  ctx.fillText('250 K', tx, ty1+34);
  ctx.fillStyle = '#E6EBF7'; ctx.font = '600 13px JetBrains Mono, ui-monospace, monospace';
  ctx.fillText(D.T.toFixed(1)+' K', tx, ty1+52);

  // legend
  ctx.textAlign = 'left'; ctx.font = '13px DM Sans, system-ui, sans-serif';
  ctx.fillStyle = 'rgb(217,107,255)'; ctx.beginPath(); ctx.arc(bx+8, 404, 5, 0, 6.2832); ctx.fill();
  ctx.fillStyle = '#E6EBF7'; ctx.fillText('A reactant  '+nR, bx+20, 408);
  ctx.fillStyle = 'rgb(47,224,200)'; ctx.beginPath(); ctx.arc(bx+128, 404, 5, 0, 6.2832); ctx.fill();
  ctx.fillStyle = '#E6EBF7'; ctx.fillText('B product  '+(NP-nR), bx+140, 408);
}

// ---------- concentration plot ----------
const M = {l:46, r:14, t:26, b:40};
let yMin = 0, yMax = D.c0*1.08;
function computeRange(){
  yMin = 0; yMax = D.c0*1.08;
  const arr = D.series[method] || [];
  for(const v of arr){ if(v===null) continue; if(v>yMax) yMax=v*1.05; if(v<yMin) yMin=v*1.05; }
  yMax = Math.min(yMax, D.c0*6); yMin = Math.max(yMin, -D.c0*6);
}
const PX = t => M.l + (t/TF)*(PW-M.l-M.r);
const PY = v => M.t + (1-(v-yMin)/(yMax-yMin))*(PH-M.t-M.b);

function strokeSeries(ctx, arr, color, width, dash, alpha){
  ctx.save();
  ctx.beginPath(); ctx.rect(M.l, M.t-4, PW-M.l-M.r, PH-M.t-M.b+8); ctx.clip();
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash||[]);
  ctx.lineJoin = 'round';
  ctx.beginPath(); let pen = false;
  for(let i=0;i<N;i++){
    const v = arr[i];
    if(v===null){ pen=false; continue; }
    const x = PX(D.t[i]), y = PY(v);
    if(!pen){ ctx.moveTo(x,y); pen=true; } else { ctx.lineTo(x,y); }
  }
  ctx.stroke();
  ctx.restore();
}

function drawPlot(){
  if(!P) return;
  const ctx = P;
  ctx.clearRect(0,0,PW,PH);
  ctx.font = '11px JetBrains Mono, ui-monospace, monospace';
  ctx.fillStyle = '#8A96BC'; ctx.strokeStyle = 'rgba(138,150,188,.16)'; ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for(let i=0;i<=4;i++){
    const v = yMin + (yMax-yMin)*i/4, y = PY(v);
    ctx.beginPath(); ctx.moveTo(M.l,y); ctx.lineTo(PW-M.r,y); ctx.stroke();
    ctx.fillText(v.toFixed(2), M.l-6, y+4);
  }
  ctx.textAlign = 'center';
  for(let i=0;i<=5;i++){
    const t = TF*i/5, x = PX(t);
    ctx.fillText((t<10?t.toFixed(1):t.toFixed(0)), x, PH-M.b+16);
  }
  ctx.textAlign = 'left';
  ctx.fillText('C (mol/L)', M.l, 14);
  ctx.textAlign = 'center'; ctx.fillText('t (s)', (M.l+PW-M.r)/2, PH-6);

  const col = COLORS[method];
  strokeSeries(ctx, D.series.Exact, '#E6EBF7', 1.4, [5,4], .65);
  if(method !== 'Exact'){
    strokeSeries(ctx, D.series[method], col, 2.2, [], .30);
    // played portion
    ctx.save();
    ctx.beginPath(); ctx.rect(0,0,PX(tNow),PH); ctx.clip();
    strokeSeries(ctx, D.series[method], col, 2.8, [], 1);
    ctx.restore();
  }

  // playhead
  const px = PX(tNow);
  ctx.strokeStyle = 'rgba(230,235,247,.55)'; ctx.lineWidth = 1; ctx.setLineDash([3,3]);
  ctx.beginPath(); ctx.moveTo(px, M.t-4); ctx.lineTo(px, PH-M.b); ctx.stroke(); ctx.setLineDash([]);
  const ce = sample('Exact', tNow);
  if(ce !== null){ ctx.fillStyle = '#E6EBF7'; ctx.beginPath(); ctx.arc(px, clamp(PY(ce),M.t,PH-M.b), 4, 0, 6.2832); ctx.fill(); }
  if(method !== 'Exact'){
    const cm = sample(method, tNow);
    if(cm !== null){
      const py = clamp(PY(cm), M.t, PH-M.b);
      ctx.fillStyle = col; ctx.strokeStyle = '#0A0F1F'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(px, py, 6, 0, 6.2832); ctx.fill(); ctx.stroke();
    }
  }
  // legend
  ctx.textAlign = 'left'; ctx.font = '12px DM Sans, system-ui, sans-serif';
  const lx = Math.max(M.l+90, PW-M.r-190);
  ctx.strokeStyle = '#E6EBF7'; ctx.lineWidth = 1.4; ctx.setLineDash([5,4]);
  ctx.beginPath(); ctx.moveTo(lx, 12); ctx.lineTo(lx+18, 12); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#8A96BC'; ctx.fillText('exact', lx+24, 16);
  if(method !== 'Exact'){
    ctx.strokeStyle = col; ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(lx+76, 12); ctx.lineTo(lx+94, 12); ctx.stroke();
    ctx.fillStyle = '#8A96BC'; ctx.fillText(method, lx+100, 16);
  }
}

// ---------- readouts ----------
const elT=$('r_t'), elC=$('r_c'), elX=$('r_x'), elR=$('r_r'), elE=$('r_e'), badge=$('badge');
function fmtE(v){ if(v===0) return '0'; return v.toExponential(1).replace('e+','e').replace('e-','e−'); }
function updateReadouts(){
  elT.textContent = tNow.toFixed(2);
  const c = sample(method, tNow), ce = sample('Exact', tNow);
  if(c === null){
    elC.textContent = '—'; elX.textContent = '—'; elR.textContent = '—'; elE.textContent = '—';
    badge.style.display = 'inline-block';
  } else {
    badge.style.display = 'none';
    elC.textContent = c.toFixed(4);
    elX.textContent = (100*(D.c0-c)/D.c0).toFixed(2);
    elR.textContent = rateOf(c).toPrecision(3);
    elE.textContent = ce===null ? '—' : fmtE(Math.abs(c-ce));
    fracNow = clamp(c/D.c0, 0, 1);
  }
  $('scrub').value = Math.round(1000*tNow/TF);
}

// ---------- controls ----------
const playBtn = $('play'), scrub = $('scrub');
function syncBtn(){ playBtn.textContent = playing ? 'Pause' : (tNow >= TF ? 'Replay' : 'Play'); }
playBtn.addEventListener('click', ()=>{
  if(!playing && tNow >= TF) tNow = 0;
  playing = !playing; last = null; syncBtn();
});
scrub.addEventListener('input', ()=>{ tNow = (scrub.value/1000)*TF; playing = false; syncBtn(); });

function chips(container, items, isOn, onPick, colorOf){
  container.innerHTML = '';
  for(const it of items){
    const b = document.createElement('button');
    b.className = 'chip' + (isOn(it) ? ' on' : '');
    b.textContent = it.label;
    b.style.setProperty('--c', colorOf(it));
    b.addEventListener('click', ()=>{ onPick(it); build(); });
    container.appendChild(b);
  }
}
function build(){
  const ms = ['Exact','Euler','Heun','RK4'].filter(n => D.series[n]).map(n=>({id:n,label:n}));
  chips($('mchips'), ms, it=>it.id===method, it=>{ method=it.id; computeRange(); }, it=>COLORS[it.id]);
  const ss = [.5,1,2,4].map(s=>({id:s,label:s+'×'}));
  chips($('schips'), ss, it=>it.id===speed, it=>{ speed=it.id; }, ()=>'#8A96BC');
}

function scrubTo(e){
  const r = cp.getBoundingClientRect();
  const f = (e.clientX - r.left - M.l) / (r.width - M.l - M.r);
  tNow = clamp(f,0,1)*TF; playing = false; syncBtn();
}
let drag = false;
cp.addEventListener('pointerdown', e=>{ drag = true; try{cp.setPointerCapture(e.pointerId);}catch(_){} scrubTo(e); });
cp.addEventListener('pointermove', e=>{ if(drag) scrubTo(e); });
cp.addEventListener('pointerup', ()=>{ drag = false; });
cp.addEventListener('pointercancel', ()=>{ drag = false; });

// ---------- main loop ----------
function loop(ts){
  if(last === null) last = ts;
  const ds = Math.min((ts-last)/1000, .05); last = ts;
  if(playing){
    tNow += ds * speed * (TF/BASE_SECONDS);
    if(tNow >= TF){ tNow = TF; playing = false; syncBtn(); }
  }
  updateReadouts();
  drawVessel(ds);
  drawPlot();
  requestAnimationFrame(loop);
}
computeRange(); build(); syncBtn(); updateReadouts();
requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def hero_html(payload: Dict[str, object]) -> str:
    """Return the full HTML document for the animated reactor widget."""
    return HERO_TEMPLATE.replace("__DATA__", json.dumps(payload, allow_nan=False))
