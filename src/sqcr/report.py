"""Standalone HTML reports (no external assets, no network).

Each flight report embeds the original traces and the ranked events as
JSON, and draws everything with a small built-in SVG chart. Selecting an
event (in the list or on the overview) shows its time and altitude range,
the original traces around it, the samples that triggered it, the detector's
evidence, and the raw measurement rows.
"""

from __future__ import annotations

import html
import json
import math

import numpy as np
import pandas as pd

from .channels import LABEL, UNITS
from .ingest import Flight
from .phases import label_phases
from .review import KIND_HELP


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    return v


def _series(df: pd.DataFrame) -> dict:
    cols = {"t": "time_s", "z": "height_m", "p": "pressure_hpa", "temp_c": "temp_c", "rh_pct": "rh_pct",
            "q_t": "q_t", "q_rh": "q_rh", "idx": "orig_idx"}
    out = {k: _clean(df[c].to_numpy()) for k, c in cols.items()}
    out["phase"] = list(label_phases(df))
    return out


def _events(ev: pd.DataFrame) -> list[dict]:
    rows = []
    for r in ev.to_dict("records"):
        r["evidence"] = json.loads(r["evidence"]) if isinstance(r["evidence"], str) else {}
        rows.append(_clean(r))
    return rows


def render_flight(f: Flight, summary: dict, ev: pd.DataFrame, model: dict, digest: str) -> str:
    data = {
        "flight": _clean(summary),
        "method": {"name": model["method"], "threshold": model["threshold"],
                   "list_threshold": model["list_threshold"], "budget": model["budget_alerts_per_flight"],
                   "trained_on": len(model.get("trained_on", [])), "digest": digest},
        "series": _series(f.data),
        "events": _events(ev),
        "labels": LABEL, "units": UNITS, "kind_help": KIND_HELP,
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    title = f"Sounding QC review · {f.flight_id}"
    return (TEMPLATE.replace("{{TITLE}}", html.escape(title))
            .replace("{{CSS}}", CSS).replace("{{JS}}", JS).replace("{{DATA}}", payload))


def render_index(idx: pd.DataFrame, model: dict, digest: str) -> str:
    rows = []
    for r in idx.sort_values("release_utc").to_dict("records"):
        rows.append(
            f"<tr><td><a href='{html.escape(r['flight_id'])}.html'>{html.escape(r['flight_id'])}</a></td>"
            f"<td>{html.escape(str(r['release_utc']))}</td><td>{html.escape(str(r['site'] or ''))}</td>"
            f"<td class=num>{r['n_samples']}</td><td class=num>{r['max_height_m']:.0f}</td>"
            f"<td class=num><b>{r['n_shortlist']}</b></td><td class=num>{r['n_full']}</td>"
            f"<td>{html.escape(r['top_event'])}</td></tr>")
    body = f"""<header class=top><div><div class=eyebrow>Sounding QC review</div><h1>{len(idx)} flights</h1>
<p class=sub>Method {html.escape(model['method'])} · review threshold {model['threshold']:.3f}
(≈{model['budget_alerts_per_flight']:g} alerts per unmodified validation flight) · config {digest}</p></div></header>
<main><table class=grid><thead><tr><th>Flight</th><th>Release (UTC)</th><th>Site</th><th class=num>Samples</th>
<th class=num>Max height (m)</th><th class=num>Shortlist</th><th class=num>Full list</th><th>Top event</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></main>"""
    return (f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Sounding QC review · index</title><style>{CSS}</style></head><body>{body}</body></html>")


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}}</title>
<style>{{CSS}}</style>
</head>
<body>
<header class="top">
  <div>
    <div class="eyebrow">Sounding QC review</div>
    <h1 id="h-title"></h1>
    <p class="sub" id="h-sub"></p>
  </div>
  <dl class="facts" id="h-facts"></dl>
</header>
<main>
  <section class="card">
    <div class="card-head">
      <h2>Whole flight</h2>
      <div class="legend"><span class="sw t"></span>Temperature event <span class="sw rh"></span>RH event
        <span class="hint">Click a shaded band to open it. Hover for values.</span></div>
    </div>
    <div id="overview" class="chart"></div>
  </section>
  <div class="cols">
    <section class="card list">
      <div class="card-head">
        <h2>Ranked events</h2>
        <label class="toggle"><input type="checkbox" id="show-full"> full list</label>
      </div>
      <p class="note" id="list-note"></p>
      <ol id="events"></ol>
    </section>
    <section class="card detail" id="detail">
      <p class="empty">No event selected.</p>
    </section>
  </div>
</main>
<footer id="foot"></footer>
<script id="data" type="application/json">{{DATA}}</script>
<script>{{JS}}</script>
</body>
</html>
"""

CSS = r"""
:root{--bg:#f6f7f9;--card:#fff;--ink:#14181f;--mute:#5b6472;--line:#e3e6eb;--grid:#eef0f3;
--t:#c2410c;--t-soft:rgba(194,65,12,.13);--rh:#1d4ed8;--rh-soft:rgba(29,78,216,.12);--hl:#fff4d6;--acc:#0f766e}
@media (prefers-color-scheme:dark){:root{--bg:#0f1217;--card:#171b22;--ink:#e7eaf0;--mute:#9aa3b2;--line:#2a313c;
--grid:#222832;--t:#fb923c;--t-soft:rgba(251,146,60,.16);--rh:#60a5fa;--rh-soft:rgba(96,165,250,.16);--hl:#3a3220;--acc:#2dd4bf}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
header.top{display:flex;gap:24px;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;padding:22px 28px 16px;border-bottom:1px solid var(--line);background:var(--card)}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--acc);font-weight:600}
h1{margin:2px 0 4px;font-size:22px;font-weight:650}
h2{margin:0;font-size:15px;font-weight:650}
.sub{margin:0;color:var(--mute)}
.facts{display:grid;grid-template-columns:repeat(4,auto);gap:4px 22px;margin:0}
.facts div{display:flex;flex-direction:column}.facts dt{font-size:11px;color:var(--mute);text-transform:uppercase;letter-spacing:.05em}
.facts dd{margin:0;font-variant-numeric:tabular-nums;font-weight:600}
main{padding:18px 28px;display:flex;flex-direction:column;gap:18px;max-width:1500px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:8px;flex-wrap:wrap}
.legend{color:var(--mute);font-size:12px;display:flex;align-items:center;gap:6px}
.sw{display:inline-block;width:14px;height:10px;border-radius:2px;margin-left:8px}.sw.t{background:var(--t-soft);border:1px solid var(--t)}.sw.rh{background:var(--rh-soft);border:1px solid var(--rh)}
.hint{margin-left:12px}
.cols{display:grid;grid-template-columns:minmax(300px,380px) 1fr;gap:18px;align-items:start}
@media (max-width:900px){.cols{grid-template-columns:1fr}.facts{grid-template-columns:repeat(2,auto)}}
.list ol{list-style:none;margin:0;padding:0;max-height:760px;overflow:auto}
.list li{border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin-bottom:6px;cursor:pointer}
.list li:hover{border-color:var(--mute)}.list li.sel{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc)}
.list li.below{opacity:.72}
.ev-top{display:flex;justify-content:space-between;gap:8px}.ev-rank{color:var(--mute);font-variant-numeric:tabular-nums}
.ev-meta{color:var(--mute);font-size:12px;font-variant-numeric:tabular-nums}
.pill{display:inline-block;font-size:11px;font-weight:600;padding:1px 7px;border-radius:999px;border:1px solid currentColor;margin-right:4px}
.pill.temp_c{color:var(--t)}.pill.rh_pct{color:var(--rh)}.pill.kind{color:var(--ink);border-color:var(--line);background:var(--bg)}
.pill.review,.pill.unclassified{color:#a16207}
.note{color:var(--mute);font-size:12px;margin:0 0 8px}
.toggle{font-size:12px;color:var(--mute);cursor:pointer}
.detail h3{margin:0 0 2px;font-size:17px}.detail .why{margin:4px 0 10px}
.kv{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin:10px 0}
.kv div{background:var(--bg);border-radius:6px;padding:6px 8px}.kv dt{font-size:11px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}.kv dd{margin:0;font-weight:600;font-variant-numeric:tabular-nums}
.help{color:var(--mute);font-size:13px;border-left:3px solid var(--line);padding-left:10px;margin:8px 0}
.empty{color:var(--mute)}
table.grid{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
table.grid th,table.grid td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
table.grid th{color:var(--mute);font-weight:600;position:sticky;top:0;background:var(--card)}
table.grid td.num,table.grid th.num{text-align:right}
table.grid tr.trig td{background:var(--hl)}table.grid td.focus{font-weight:700}
.tablewrap{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:8px;margin-top:8px}
details summary{cursor:pointer;color:var(--mute);margin-top:10px}
pre{background:var(--bg);padding:8px;border-radius:6px;overflow:auto;font-size:12px}
.chart{position:relative}.chart svg{display:block;width:100%;height:auto;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);white-space:nowrap;font-variant-numeric:tabular-nums;display:none;z-index:5}
footer{color:var(--mute);font-size:12px;padding:6px 28px 28px;max-width:1500px;margin:0 auto}
a{color:var(--acc)}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const S = D.series, N = S.t.length, CH = {temp_c:'temp_c', rh_pct:'rh_pct'};
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (v, d=1) => (v===null||v===undefined||Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
const mmss = s => { if (s===null) return '–'; const m=Math.floor(s/60), r=Math.round(s-m*60); return m+':'+String(r).padStart(2,'0'); };
const QC = {1:'good',2:'maybe',3:'bad',4:'estimated',9:'missing',99:'unchecked'};
const COMP = {temp_c:'rh_pct', rh_pct:'temp_c'};
let selected = null, showFull = false;

function niceTicks(lo, hi, n=5){ if(!(hi>lo)){hi=lo+1;} const span=hi-lo, step0=span/n, mag=Math.pow(10,Math.floor(Math.log10(step0)));
  const step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>s>=step0); const out=[]; for(let v=Math.ceil(lo/step)*step; v<=hi+1e-9; v+=step) out.push(+v.toFixed(10)); return out; }
const NS='http://www.w3.org/2000/svg';
function el(tag, attrs={}, parent){ const e=document.createElementNS(NS,tag); for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }

// Stacked panels sharing an x axis. panels: [{label, series:[{y,color,w,dots,hi}], invert, h}], bands:[{x0,x1,panel,color,fill,id,dash}]
function chart(host, x, panels, opts={}){
  host.innerHTML=''; const W=opts.width||1100, L=64, R=16, T=8, GAP=14, XAX=30;
  const H = T + panels.reduce((a,p)=>a+(p.h||110)+GAP,0) + XAX;
  const svg = el('svg',{viewBox:`0 0 ${W} ${H}`, role:'img'}, host);
  const xs = x.filter(v=>v!==null); const x0=opts.x0??Math.min(...xs), x1=opts.x1??Math.max(...xs);
  const sx = v => L + (v-x0)/(x1-x0||1)*(W-L-R);
  const grid=css('--grid'), mute=css('--mute'), ink=css('--ink');
  let y=T; const geo=[];
  panels.forEach((p,pi)=>{
    const h=p.h||110, vals=[]; p.series.forEach(s=>s.y.forEach((v,i)=>{ if(v!==null && x[i]!==null && x[i]>=x0 && x[i]<=x1) vals.push(v); }));
    let lo=Math.min(...vals), hi=Math.max(...vals); if(!(hi>lo)){lo-=1;hi+=1;} const pad=(hi-lo)*.06; lo-=pad; hi+=pad;
    const sy = v => p.invert ? y + (v-lo)/(hi-lo)*h : y + h - (v-lo)/(hi-lo)*h;
    geo.push({y,h,sy,lo,hi,p});
    niceTicks(lo,hi,4).forEach(t=>{ const yy=sy(t); if(yy<y-1||yy>y+h+1) return; el('line',{x1:L,x2:W-R,y1:yy,y2:yy,stroke:grid},svg);
      const tx=el('text',{x:L-6,y:yy+4,'text-anchor':'end','font-size':11,fill:mute},svg); tx.textContent=t; });
    const lab=el('text',{x:14,y:y+h/2,'font-size':11.5,fill:mute,transform:`rotate(-90 14 ${y+h/2})`,'text-anchor':'middle'},svg); lab.textContent=p.label;
    (opts.bands||[]).filter(b=>b.panel===pi).forEach(b=>{ const a=sx(Math.max(b.x0,x0)), c=sx(Math.min(b.x1,x1)); if(c<L||a>W-R) return;
      const r=el('rect',{x:a-2,y:y,width:Math.max(4,c-a+4),height:h,fill:b.fill,stroke:b.color,'stroke-width':b.sel?2:1,'stroke-dasharray':b.dash?'3 3':'',rx:2},svg);
      if(b.id){ r.style.cursor='pointer'; r.addEventListener('click',()=>select(b.id,true)); } });
    p.series.forEach(s=>{ let d='', pen=false; s.y.forEach((v,i)=>{ const xv=x[i]; if(v===null||xv===null||xv<x0||xv>x1){pen=false;return;}
        d+=(pen?'L':'M')+sx(xv).toFixed(1)+','+sy(v).toFixed(1); pen=true; });
      el('path',{d,fill:'none',stroke:s.color,'stroke-width':s.w||1.3,'stroke-linejoin':'round',opacity:s.op||1},svg);
      if(s.dots) s.y.forEach((v,i)=>{ if(v===null||x[i]<x0||x[i]>x1) return; const big=s.hi&&s.hi.has(i);
        el('circle',{cx:sx(x[i]),cy:sy(v),r:big?4.2:2.2,fill:big?s.color:css('--card'),stroke:s.color,'stroke-width':big?1.5:1},svg); }); });
    y+=h+GAP;
  });
  niceTicks(x0,x1,8).forEach(t=>{ const xx=sx(t); el('line',{x1:xx,x2:xx,y1:y-GAP,y2:y-GAP+4,stroke:mute},svg);
    const tx=el('text',{x:xx,y:y-GAP+16,'text-anchor':'middle','font-size':11,fill:mute},svg); tx.textContent=t; });
  const xl=el('text',{x:(L+W-R)/2,y:H-2,'text-anchor':'middle','font-size':11.5,fill:mute},svg); xl.textContent=opts.xlabel||'';
  // hover
  const tip=document.createElement('div'); tip.className='tip'; host.appendChild(tip);
  const vline=el('line',{y1:T,y2:y-GAP,stroke:ink,'stroke-width':.6,opacity:0},svg);
  svg.addEventListener('mousemove',ev=>{ const pt=svg.getBoundingClientRect(), fx=(ev.clientX-pt.left)/pt.width*W;
    if(fx<L||fx>W-R){tip.style.display='none';vline.setAttribute('opacity',0);return;}
    const xv=x0+(fx-L)/(W-L-R)*(x1-x0); let best=-1,bd=1e18; x.forEach((v,i)=>{ if(v!==null){const d=Math.abs(v-xv); if(d<bd){bd=d;best=i;}} });
    if(best<0) return; vline.setAttribute('x1',sx(x[best])); vline.setAttribute('x2',sx(x[best])); vline.setAttribute('opacity',.5);
    tip.innerHTML = (opts.tip? opts.tip(best) : ''); tip.style.display='block';
    const hx=(ev.clientX-pt.left); tip.style.left=(hx> pt.width*0.7 ? hx-tip.offsetWidth-12 : hx+12)+'px'; tip.style.top=(ev.clientY-pt.top+8)+'px'; });
  svg.addEventListener('mouseleave',()=>{tip.style.display='none';vline.setAttribute('opacity',0);});
}

const tmin = S.t.map(v=>v===null?null:v/60);
function tipAt(i){ return `<b>sample ${S.idx[i]}</b> · ${mmss(S.t[i])} · ${S.phase[i]}<br>`+
  `T ${fmt(S.temp_c[i])} °C · RH ${fmt(S.rh_pct[i])} %<br>z ${fmt(S.z[i],0)} m · p ${fmt(S.p[i])} hPa`; }

function visibleEvents(){ return D.events.filter(e=>showFull || e.in_shortlist); }

function drawOverview(){
  const bands = visibleEvents().map(e=>({x0:e.time_start_s/60-0.04, x1:e.time_end_s/60+0.04, panel:e.channel==='temp_c'?0:1,
      color:e.channel==='temp_c'?css('--t'):css('--rh'), fill:e.channel==='temp_c'?css('--t-soft'):css('--rh-soft'),
      id:e.event_id, dash:!e.in_shortlist, sel:selected===e.event_id}));
  chart(document.getElementById('overview'), tmin, [
    {label:'Temperature (°C)', series:[{y:S.temp_c,color:css('--t')}], h:120},
    {label:'RH (%)', series:[{y:S.rh_pct,color:css('--rh')}], h:120},
    {label:'Height (m)', series:[{y:S.z,color:css('--mute')}], h:70},
    {label:'Pressure (hPa)', series:[{y:S.p,color:css('--mute')}], h:70, invert:true},
  ], {bands, xlabel:'Time since launch (min)', tip:tipAt});
}

function drawList(){
  const ol=document.getElementById('events'); ol.innerHTML='';
  const vis=visibleEvents(), nShort=D.events.filter(e=>e.in_shortlist).length;
  document.getElementById('list-note').textContent = showFull
    ? `${D.events.length} events (dashed = below the review threshold). Ranked by rarity on unmodified training flights.`
    : `${nShort} event${nShort===1?'':'s'} above the review threshold (≈${D.method.budget} per unmodified flight). Tick "full list" for ${D.events.length - nShort} more.`;
  if(!vis.length){ ol.innerHTML='<li class=empty>Nothing above the review threshold on this flight.</li>'; return; }
  vis.forEach(e=>{ const li=document.createElement('li'); if(!e.in_shortlist) li.classList.add('below'); if(selected===e.event_id) li.classList.add('sel');
    li.innerHTML = `<div class=ev-top><div><span class="pill ${e.channel}">${e.channel==='temp_c'?'Temp':'RH'}</span><span class="pill kind ${e.kind}">${e.kind}</span></div><span class=ev-rank>#${e.rank}</span></div>`+
      `<div class=ev-meta>${mmss(e.time_start_s)}–${mmss(e.time_end_s)} · ${fmt(e.height_start_m,0)}–${fmt(e.height_end_m,0)} m · ${e.phase}</div>`;
    li.addEventListener('click',()=>select(e.event_id,false)); ol.appendChild(li); });
}

function kv(pairs){ return '<dl class=kv>'+pairs.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')+'</dl>'; }

function select(id, fromChart){
  selected=id; const e=D.events.find(x=>x.event_id===id); if(!e) return;
  if(!e.in_shortlist && !showFull){ showFull=true; document.getElementById('show-full').checked=true; }
  drawList(); drawOverview();
  const ch=e.channel, comp=COMP[ch], s=e.start_idx, en=e.end_idx, n=en-s+1, pad=Math.max(12, n*2);
  const lo=Math.max(0,s-pad), hi=Math.min(N-1,en+pad);
  const trig=new Set(); for(let i=s;i<=en;i++) trig.add(i);
  const ev=e.evidence||{}, chColor=ch==='temp_c'?css('--t'):css('--rh'), cColor=comp==='temp_c'?css('--t'):css('--rh');
  const rarity = ev.expected_per_flight_at_or_above;
  const det=document.getElementById('detail');
  det.innerHTML = `<div class=ev-top><div><span class="pill ${ch}">${D.labels[ch]}</span><span class="pill kind ${e.kind}">${e.kind}</span></div><span class=ev-rank>rank #${e.rank} · ${e.event_id}</span></div>`+
    `<h3>${D.labels[ch]} ${e.kind} at ${mmss(e.time_start_s)}${n>1?'–'+mmss(e.time_end_s):''} (${fmt(e.height_start_m,0)}${n>1?'–'+fmt(e.height_end_m,0):''} m)</h3>`+
    `<p class=why>${e.reason}</p>`+
    `<p class=help>${D.kind_help[e.kind]||''}</p>`+
    kv([['Samples', `${s}–${en} (${n})`],['Time since launch', `${mmss(e.time_start_s)} – ${mmss(e.time_end_s)}`],
        ['Height', `${fmt(e.height_start_m,0)} → ${fmt(e.height_end_m,0)} m`],['Altitude change', `${e.dz_m>=0?'+':''}${fmt(e.dz_m,0)} m`],
        ['Pressure', `${fmt(e.pressure_max_hpa)} → ${fmt(e.pressure_min_hpa)} hPa`],['Flight phase', e.phase],
        ['Score', fmt(e.score,2)],['Rarity', rarity!=null? `≈${rarity<0.01? rarity.toExponential(1): fmt(rarity,2)} per flight at this score` : '–'],
        ['Shortlisted', e.in_shortlist?'yes':'no (full list)']])+
    `<div id=zoom class=chart></div>`+
    `<h2 style="margin-top:14px">Measurements around the event</h2><p class=note>Original values as read from the source file. Highlighted rows triggered the alert. QC = archive flag.</p>`+
    `<div class=tablewrap><table class=grid><thead><tr><th class=num>Sample</th><th class=num>t (s)</th><th class=num>Height (m)</th><th class=num>Δz (m)</th><th class=num>Pressure (hPa)</th><th class=num>T (°C)</th><th class=num>RH (%)</th><th>QC T</th><th>QC RH</th><th>Phase</th></tr></thead><tbody>`+
    Array.from({length:hi-lo+1},(_,k)=>lo+k).map(i=>`<tr class="${trig.has(i)?'trig':''}"><td class=num>${S.idx[i]}</td><td class=num>${fmt(S.t[i],0)}</td><td class=num>${fmt(S.z[i],0)}</td><td class=num>${i>0&&S.z[i]!==null&&S.z[i-1]!==null?fmt(S.z[i]-S.z[i-1],0):'–'}</td><td class=num>${fmt(S.p[i])}</td>`+
      `<td class="num ${ch==='temp_c'?'focus':''}">${fmt(S.temp_c[i])}</td><td class="num ${ch==='rh_pct'?'focus':''}">${fmt(S.rh_pct[i])}</td>`+
      `<td>${QC[S.q_t[i]]||'–'}</td><td>${QC[S.q_rh[i]]||'–'}</td><td>${S.phase[i]}</td></tr>`).join('')+
    `</tbody></table></div>`+
    `<details><summary>Detector evidence (raw)</summary><pre>${JSON.stringify(ev,null,2)}</pre></details>`;
  const ys = a => a.map((v,i)=>(i<lo||i>hi)?null:v);
  chart(document.getElementById('zoom'), tmin, [
    {label:`${D.labels[ch]} (${D.units[ch]})`, series:[{y:ys(S[ch]),color:chColor,dots:true,hi:trig,w:1.6}], h:150},
    {label:`${D.labels[comp]} (${D.units[comp]})`, series:[{y:ys(S[comp]),color:cColor,dots:true,op:.8}], h:95},
    {label:'Height (m)', series:[{y:ys(S.z),color:css('--mute'),dots:true}], h:70},
  ], {x0:tmin[lo], x1:tmin[hi], xlabel:'Time since launch (min)', tip:tipAt, width:900,
      bands:[0,1,2].map(p=>({x0:e.time_start_s/60-0.06,x1:e.time_end_s/60+0.06,panel:p,color:chColor,fill:ch==='temp_c'?css('--t-soft'):css('--rh-soft')}))});
  if(fromChart) det.scrollIntoView({behavior:'smooth', block:'start'});
}

function header(){
  const f=D.flight;
  document.getElementById('h-title').textContent = `Flight ${f.flight_id}`;
  document.getElementById('h-sub').textContent = `${f.release_utc||''} UTC · ${f.site||''} · ${f.source_file}${f.sonde?' · '+f.sonde:''}`;
  const share = Object.entries(f.phase_share||{}).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${k} ${Math.round(v*100)}%`).join(', ');
  document.getElementById('h-facts').innerHTML = [['Samples',f.n_samples],['Cadence',fmt(f.cadence_s,0)+' s'],['Duration',fmt(f.duration_min,0)+' min'],
    ['Max height',fmt(f.max_height_m,0)+' m'],['Median ascent',fmt(f.median_ascent_ms,1)+' m/s'],['Phases',share],
    ['Shortlist',D.events.filter(e=>e.in_shortlist).length],['Full list',D.events.length]]
    .map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  document.getElementById('foot').innerHTML = `Method <b>${D.method.name}</b>, frozen config ${D.method.digest}: review threshold ${fmt(D.method.threshold,3)}, `+
    `full-list threshold ${fmt(D.method.list_threshold,3)}, calibrated on ${D.method.trained_on} unmodified training flights. `+
    `Scores are rarity: −log10 of how many candidates per unmodified flight score at least this high. Raw observations are shown unmodified; nothing in this report was repaired or interpolated.`;
}

document.getElementById('show-full').addEventListener('change',ev=>{ showFull=ev.target.checked; drawList(); drawOverview(); });
header(); drawList(); drawOverview();
const first = D.events.find(e=>e.in_shortlist); if(first) select(first.event_id,false);
"""
