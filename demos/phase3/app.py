"""Member 5: Phase 3 cached application (football analytics + integrated evidence viewer).

Composition, not modification: the historical GUIs (demos/member1/app.py, demos/phase2/launch.py) are left
unchanged and are only referenced (their launch command is shown in the provenance view). This app:

* serves ONLY cached, hash-verified artifacts (Member 5 run outputs and an upstream bundle of other members'
  real artifacts); it never imports a detector/tracker and never runs inference on page load;
* shows every missing artifact as an explicit availability state, never as fake data;
* synchronises the video frame view, GT / baseline (T0) / improved (T1b) track overlays and the 2-D tactical
  board on one frame index (t = frame / fps);
* shows per-player heatmaps, speed series and workload rows (metric views only if the W1 gate passed).

Python API (testable without a socket): ``app = create_app(manifest, registry, root)``;
``app.api('/api/frame', {'f': '0'})`` -> dict; ``app.serve(port)`` -> ThreadingHTTPServer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Any

SOURCE_LABELS = {"GT": "Ground truth (annotation)", "T0_reference": "Baseline tracks T0 (Phase 2 ByteTrack)",
                 "T1b_stricter_births": "Improved tracks T1b (Member 3 selected)"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as s:
        return list(csv.DictReader(s))


def _inside(base: Path, rel: str) -> Path | None:
    """Resolve rel under base; None on traversal or missing file."""
    try:
        target = (base / rel).resolve()
    except (OSError, ValueError):
        return None
    if not target.is_relative_to(base.resolve()) or not target.is_file():
        return None
    return target


class Phase3App:
    """Cached evidence viewer. All state is loaded and verified once in ``__init__``."""

    def __init__(self, artifact_manifest: dict, registry: dict, artifact_root: Path):
        self.root = Path(artifact_root).resolve()
        self.manifest = dict(artifact_manifest or {})
        self.registry = dict(registry or {})
        self.problems: list[str] = []
        run_rel = self.manifest.get("member5_run")
        self.run = (self.root / run_rel).resolve() if run_rel else None
        up_rel = self.manifest.get("upstream")
        self.upstream = (self.root / up_rel).resolve() if up_rel else None
        self.verified: dict[str, str] = {}
        self.run_manifest: dict[str, Any] = {}
        self.cache: dict[str, Any] | None = None
        self.results: dict[str, Any] = {}
        self.upstream_manifest: dict[str, Any] = {"items": []}
        self._load_run()
        self._load_upstream()

    # ---------------------------------------------------------------------------------------------- loading
    def _load_run(self) -> None:
        if self.run is None or not (self.run / "manifest.json").is_file():
            self.problems.append("Member 5 run not available: no manifest.json")
            return
        self.run_manifest = json.loads((self.run / "manifest.json").read_text(encoding="utf-8"))
        for rel, digest in self.run_manifest.get("output_hashes", {}).items():
            path = _inside(self.run, rel)
            if path is None:
                self.verified[rel] = "missing"
            else:
                self.verified[rel] = "ok" if _sha256(path) == digest else "hash mismatch"
        bad = [k for k, v in self.verified.items() if v != "ok"]
        if bad:
            self.problems.append(f"{len(bad)} run artifacts failed verification and are not served: {bad[:5]}")
        if self.verified.get("w3/gui_cache.json") == "ok":
            self.cache = json.loads((self.run / "w3" / "gui_cache.json").read_text(encoding="utf-8"))
        else:
            self.problems.append("GUI cache missing or unverified: frame/tactical views unavailable")
        if self.verified.get("results.json") == "ok":
            self.results = json.loads((self.run / "results.json").read_text(encoding="utf-8"))

    def _load_upstream(self) -> None:
        if self.upstream is None or not (self.upstream / "upstream_manifest.json").is_file():
            self.upstream_manifest = {"items": [], "note": "no upstream bundle configured"}
            return
        doc = json.loads((self.upstream / "upstream_manifest.json").read_text(encoding="utf-8"))
        for item in doc.get("items", []):
            if item.get("path"):
                p = _inside(self.upstream, item["path"])
                item["status"] = "missing" if p is None else ("ok" if _sha256(p) == item.get("sha256") else
                                                              "hash mismatch")
            else:
                item["status"] = item.get("status", "not available")
        self.upstream_manifest = doc

    def _ok(self, rel: str) -> bool:
        return self.verified.get(rel) == "ok"

    def _table(self, rel: str) -> list[dict[str, str]] | None:
        return _read_csv(self.run / rel) if self._ok(rel) else None

    # ---------------------------------------------------------------------------------------------- API
    def api(self, endpoint: str, query: dict[str, str] | None = None) -> dict[str, Any]:
        q = query or {}
        if endpoint == "/api/status":
            return self.status()
        if endpoint == "/api/frame":
            return self.frame(int(q.get("f", 0)), int(q.get("trail", 10)))
        if endpoint == "/api/players":
            return self.players()
        if endpoint == "/api/player":
            return self.player(int(q["id"]))
        if endpoint == "/api/tables":
            return self.tables()
        raise KeyError(endpoint)

    def status(self) -> dict[str, Any]:
        c = self.cache or {}
        w1 = self.results.get("w1", {})
        return {
            "run_id": self.run_manifest.get("run_id"), "match": c.get("match"), "fps": c.get("fps"),
            "split": self.run_manifest.get("split"), "git_commit": self.run_manifest.get("git_commit"),
            "metric_analytics_enabled": bool(c.get("metric_analytics_enabled")),
            "w1": {"selected": w1.get("selected"), "gate_pass": w1.get("gate_pass"),
                   "loo_median_m": w1.get("selected_loo_median_m"), "loo_p90_m": w1.get("selected_loo_p90_m")},
            "frames": {"count": len(c.get("frames", [])), "first": (c.get("frames") or [None])[0],
                       "last": (c.get("frames") or [None])[-1], "stride": c.get("frame_stride"),
                       "images_cached": bool(c.get("frame_files"))},
            "sources": {k: {"label": SOURCE_LABELS.get(k, k), "available": k in c.get("sources", {})}
                        for k in SOURCE_LABELS},
            "verified": {"ok": sum(v == "ok" for v in self.verified.values()), "total": len(self.verified)},
            "problems": self.problems,
            "upstream": self.upstream_manifest.get("items", []),
            "legacy_gui": self.manifest.get("legacy_gui"),
            "demo_video": "files/w3/demo_tactical_sync.mp4" if self._ok("w3/demo_tactical_sync.mp4") else None,
            "pitch_lines": c.get("pitch_lines", []),
        }

    def frame(self, f: int, trail: int = 10) -> dict[str, Any]:
        if not self.cache:
            return {"available": False, "reason": "GUI cache unavailable"}
        frames = self.cache["frames"]
        if f not in frames:
            f = min(frames, key=lambda v: abs(v - f))
        idx = frames.index(f)
        img = None
        if self.cache.get("frame_files"):
            rel = f"w3/frames/{f:05d}.jpg"
            img = f"files/{rel}" if _inside(self.run, rel) else None
        out = {"available": True, "frame": f, "index": idx, "t_s": f / self.cache["fps"], "image": img,
               "image_scale": self.cache.get("frame_scale"), "sources": {}, "trails": {}}
        for name, per_frame in self.cache["sources"].items():
            rows = per_frame.get(str(f), [])
            out["sources"][name] = {"boxes": rows, "on_pitch": sum(r[5] is not None for r in rows),
                                    "not_on_pitch": sum(r[5] is None for r in rows)}
            trails: dict[str, list] = {}
            for g in frames[max(0, idx - trail):idx + 1]:
                for r in per_frame.get(str(g), []):
                    if r[5] is not None:
                        trails.setdefault(str(r[0]), []).append([r[5], r[6]])
            out["trails"][name] = trails
        return out

    def players(self) -> dict[str, Any]:
        rows = self._table("tables/workload__gt__117093__full.csv")
        return {"available": rows is not None, "rows": rows or [],
                "metric_analytics_enabled": bool((self.cache or {}).get("metric_analytics_enabled"))}

    def player(self, pid: int) -> dict[str, Any]:
        wl = {r["track_id"]: r for r in (self._table("tables/workload__gt__117093__full.csv") or [])}
        ext = {r["track_id"]: r for r in (self._table("tables/workload_extended__gt__117093__full.csv") or [])}
        comp = [r for r in (self._table("w2/pred_vs_gt_player.csv") or []) if r["gt_id"] == str(pid)]
        heat = f"w3/heatmaps/gt_P{pid}.png"
        return {"id": pid, "workload": wl.get(str(pid)), "extended": ext.get(str(pid)), "comparison": comp,
                "speed": (self.cache or {}).get("gt_speed_series", {}).get(str(pid), []),
                "heatmap": f"files/{heat}" if _inside(self.run, heat) else None}

    def tables(self) -> dict[str, Any]:
        caps = {}
        if (self.run is not None) and (self.run / "figures" / "captions.json").is_file():
            caps = json.loads((self.run / "figures" / "captions.json").read_text(encoding="utf-8"))
        figs = [{"file": f"files/figures/{k}", "caption": v} for k, v in sorted(caps.items())
                if _inside(self.run, f"figures/{k}")]
        return {"w1_candidates": self._table("w1/calibration_candidates.csv"),
                "smoothing": self._table("w2/smoothing_sensitivity.csv"),
                "pred_vs_gt": self._table("w2/pred_vs_gt_summary.csv"),
                "simulation": self._table("w2/simulated_error_sensitivity.csv"),
                "smoothing_rule": self.results.get("w2", {}).get("smoothing_rule"),
                "figures": figs}

    def file(self, prefix: str, rel: str) -> tuple[bytes, str] | None:
        base = self.run if prefix == "files" else self.upstream if prefix == "upstream" else None
        if base is None:
            return None
        path = _inside(base, rel)
        if path is None:
            return None
        if prefix == "files" and rel in self.verified and self.verified[rel] != "ok":
            return None  # never serve an artifact that failed verification
        return path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"

    # ---------------------------------------------------------------------------------------------- HTTP
    def serve(self, port: int = 8770, host: str = "127.0.0.1"):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import parse_qs, unquote, urlparse

        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                url = urlparse(self.path)
                path = unquote(url.path)
                if path in ("/", "/index.html"):
                    return self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                if path.startswith("/api/"):
                    try:
                        q = {k: v[0] for k, v in parse_qs(url.query).items()}
                        body = json.dumps(app.api(path, q), default=str).encode("utf-8")
                        return self._send(200, body, "application/json")
                    except (KeyError, ValueError) as exc:
                        return self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                for prefix in ("files", "upstream"):
                    if path.startswith(f"/{prefix}/"):
                        got = app.file(prefix, path[len(prefix) + 2:])
                        if got is None:
                            return self._send(404, b"not available", "text/plain")
                        return self._send(200, got[0], got[1])
                return self._send(404, b"not found", "text/plain")

        return ThreadingHTTPServer((host, port), Handler)


def create_app(artifact_manifest: dict, registry: dict, artifact_root: Path):
    """Compose the Phase 3 cached views from verified artifacts; never infer on page load."""
    return Phase3App(artifact_manifest, registry, Path(artifact_root))


INDEX_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>SoccerTrack Phase 3 - football analytics</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f7f8;--surface:#fff;--ink:#191919;--ink2:#666;--line:#e3e5e8;--gt:#257de0;--t0:#f47230;--t1:#00b894;--warn:#b45309}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;align-items:center;gap:16px;padding:10px 20px;background:var(--surface);border-bottom:1px solid var(--line)}
header h1{font-size:16px;margin:0}header .meta{color:var(--ink2);font-size:12px}
nav{display:flex;gap:4px;padding:8px 20px;background:var(--surface);border-bottom:1px solid var(--line)}
nav button{border:1px solid var(--line);background:var(--surface);padding:6px 12px;border-radius:6px;cursor:pointer;font:inherit}
nav button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
main{padding:16px 20px}section{display:none}section.on{display:block}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:14px}
.card h2{font-size:14px;margin:0 0 8px}.muted{color:var(--ink2);font-size:12px}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
.ok{background:#e7f6ee;border-color:#9bd3b2}.na{background:#fdf2e9;border-color:#f0c49f}.bad{background:#fde8e8;border-color:#f2a5a5}
canvas{max-width:100%;display:block;border-radius:6px}
table{border-collapse:collapse;font-size:12px;width:100%}th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}
.legend span{display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:12px}
.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:1100px){.grid2{grid-template-columns:1fr}}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:12px}.figs img{width:100%;border:1px solid var(--line);border-radius:6px}
.figs figcaption{font-size:12px;color:var(--ink2)}input[type=range]{width:420px}select{font:inherit;padding:3px}
.notice{border-left:4px solid var(--warn);background:#fff7ed;padding:8px 10px;border-radius:4px;font-size:13px}
#tip{position:fixed;pointer-events:none;background:#191919;color:#fff;font-size:12px;padding:4px 7px;border-radius:4px;display:none;z-index:9}
</style></head><body>
<header><h1>SoccerTrack Phase 3 - football analytics</h1><div class="meta" id="meta">loading...</div></header>
<nav id="nav"></nav>
<main>
<section id="v-sync"><div class="card"><div class="row">
 <button id="play">&#9654; play</button><input type="range" id="slider" min="0" value="0">
 <span id="ftime" class="muted"></span>
 <label><input type="checkbox" id="cGT" checked> GT</label>
 <label><input type="checkbox" id="cT0" > T0 baseline</label>
 <label><input type="checkbox" id="cT1" checked> T1b improved</label>
 <label>tactical board source <select id="bsrc"></select></label></div>
 <div class="legend muted" style="margin-top:6px"><span><i class="sw" style="background:var(--gt)"></i>GT</span><span><i class="sw" style="background:var(--t0)"></i>T0 baseline</span><span><i class="sw" style="background:var(--t1)"></i>T1b improved</span><span>one frame index drives video, boxes and tactical board (t = frame / fps)</span></div></div>
 <div class="card"><h2>Video frame with track overlays</h2><canvas id="vid" width="2048" height="540"></canvas><div id="vidnote" class="muted"></div></div>
 <div class="card"><h2>2-D tactical board (metres, centred 105 x 68 m pitch; far touchline at top)</h2><canvas id="board" width="1050" height="700"></canvas><div id="boardnote" class="muted"></div></div>
</section>
<section id="v-players"><div class="card"><div class="row"><label>GT player <select id="psel"></select></label><span class="muted">GT-derived external-load estimates, validation clip 117093 (4 min). Not physiological or clinical measures.</span></div></div>
 <div class="grid2"><div class="card"><h2>Speed (m/s) over the full 4-minute clip (GT-derived)</h2><canvas id="spd" width="700" height="260"></canvas><div class="muted">hover for values; dashed: 5.5 / 7.0 m/s band limits</div></div>
 <div class="card"><h2>Occupancy heatmap</h2><div id="heat"></div></div></div>
 <div class="card"><h2>Workload row and tracker comparison (first 60 s)</h2><div id="ptab"></div></div>
 <div class="card"><h2>All players</h2><div id="alltab"></div></div>
</section>
<section id="v-results"><div id="tables"></div></section>
<section id="v-figs"><div class="card"><h2>Member 5 figures (this run)</h2><div class="figs" id="figs"></div></div></section>
<section id="v-upstream"><div class="card"><h2>Integrated evidence from other members</h2><div class="muted">Only real, hash-verified artifacts are shown. Missing items are listed with their status; nothing is substituted or inferred.</div><div id="up"></div></div></section>
<section id="v-prov"><div class="card"><h2>Provenance and availability</h2><div id="prov"></div></div></section>
</main><div id="tip"></div>
<script>
const COLORS={GT:'#257de0',T0_reference:'#f47230',T1b_stricter_births:'#00b894'};
const VIEWS=[['v-sync','Video + tactical board'],['v-players','Player analytics'],['v-results','Result tables'],['v-figs','Figures'],['v-upstream','Other members'],['v-prov','Provenance']];
let S=null, frames=[], lines=[], timer=null, img=new Image(), cur=null;
const $=id=>document.getElementById(id);
const j=async u=>(await fetch(u)).json();
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function nav(){const n=$('nav');VIEWS.forEach(([id,l],i)=>{const b=document.createElement('button');b.textContent=l;b.onclick=()=>show(id);b.id='b-'+id;n.appendChild(b)});
 const h=location.hash.slice(1);show(VIEWS.some(v=>v[0]===h)?h:'v-sync')}
function show(id){VIEWS.forEach(([v])=>{$(v).classList.toggle('on',v===id);$('b-'+v).classList.toggle('on',v===id)});history.replaceState(null,'','#'+id)}
function table(rows,cols,fmt){if(!rows||!rows.length)return '<div class="notice">not available in this run</div>';cols=cols||Object.keys(rows[0]);
 return '<div style="overflow:auto"><table><tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+cols.map(c=>{let v=r[c];const x=parseFloat(v);if(fmt!==false&&v!==''&&!isNaN(x)&&String(v).includes('.'))v=x.toFixed(3);return '<td>'+esc(v)+'</td>'}).join('')+'</tr>').join('')+'</table></div>'}
async function init(){nav();S=await j('/api/status');
 $('meta').textContent=`run ${S.run_id} · match ${S.match} (${S.split}) · W1 ${S.w1.selected} LOO median ${(+S.w1.loo_median_m).toFixed(2)} m · metric analytics ${S.metric_analytics_enabled?'enabled (gate passed)':'DISABLED'} · ${S.verified.ok}/${S.verified.total} artifacts hash-verified`;
 const st=await j('/api/frame?f=0'); if(st.available){frames=[];const c=S.frames;for(let f=c.first;f<=c.last;f+=c.stride)frames.push(f);$('slider').max=frames.length-1}
 Object.keys(COLORS).forEach(k=>{if(S.sources[k]&&S.sources[k].available){const o=document.createElement('option');o.value=k;o.textContent=S.sources[k].label;$('bsrc').appendChild(o)}});
 $('bsrc').value='T1b_stricter_births';
 ['slider','cGT','cT0','cT1','bsrc'].forEach(id=>$(id).addEventListener('input',()=>load(frames[+$('slider').value])));
 $('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').innerHTML='&#9654; play'}else{$('play').textContent='pause';timer=setInterval(()=>{let i=(+$('slider').value+1)%frames.length;$('slider').value=i;load(frames[i])},1000/(S.fps/S.frames.stride))}};
 const f0=+(new URLSearchParams(location.search).get('f')||0);if(frames.length){const i=Math.max(0,frames.findIndex(v=>v>=f0));$('slider').value=i;load(frames[i])} else {$('vidnote').innerHTML='<div class="notice">Frame cache not available</div>'}
 players(); results(); upstream(); prov(); figs();}
async function load(f){const d=await j('/api/frame?f='+f+'&trail=15');cur=d;$('ftime').textContent=`frame ${d.frame} · t = ${d.t_s.toFixed(2)} s`;
 if(d.image){img=new Image();img.onload=()=>drawVid(d);img.src=d.image}else{drawVid(d);$('vidnote').innerHTML='<div class="notice">Video frames were not cached in this run (boxes only).</div>'}
 drawBoard(d)}
function drawVid(d){const c=$('vid'),x=c.getContext('2d');x.fillStyle='#222';x.fillRect(0,0,c.width,c.height);if(d.image&&img.complete)x.drawImage(img,0,0,c.width,c.height);
 const s=c.width/4096,on={GT:$('cGT').checked,T0_reference:$('cT0').checked,T1b_stricter_births:$('cT1').checked};
 for(const [k,v] of Object.entries(d.sources)){if(!on[k])continue;x.strokeStyle=COLORS[k];x.lineWidth=k==='GT'?1.5:2;x.font='11px system-ui';x.fillStyle=COLORS[k];
  v.boxes.forEach(b=>{x.strokeRect(b[1]*s,b[2]*s,b[3]*s,b[4]*s);if(k!=='GT')x.fillText(b[0],b[1]*s,b[2]*s-2)})}
 $('vidnote').textContent=Object.entries(d.sources).map(([k,v])=>`${k}: ${v.boxes.length} boxes (${v.not_on_pitch} not mapped on pitch)`).join(' · ')}
function drawBoard(d){const c=$('board'),x=c.getContext('2d'),W=c.width,H=c.height,m=25,sx=(W-2*m)/105;const P=p=>[m+(p[0]+52.5)*sx,m+(34-p[1])*sx];
 x.fillStyle='#eef4ee';x.fillRect(0,0,W,H);x.strokeStyle='#9aa5b1';x.lineWidth=1.2;(cachedLines||[]).forEach(l=>{x.beginPath();l.forEach((p,i)=>{const q=P(p);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke()});
 const src=$('bsrc').value,show=['GT',src];
 show.forEach(k=>{const tr=d.trails[k]||{};x.strokeStyle=COLORS[k];x.globalAlpha=.45;x.lineWidth=2;Object.values(tr).forEach(t=>{x.beginPath();t.forEach((p,i)=>{const q=P(p);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke()});x.globalAlpha=1;
  (d.sources[k]?d.sources[k].boxes:[]).forEach(b=>{if(b[5]===null)return;const q=P([b[5],b[6]]);x.beginPath();x.arc(q[0],q[1],k==='GT'?6:9,0,7);if(k==='GT'){x.fillStyle=COLORS[k];x.fill()}else{x.strokeStyle=COLORS[k];x.lineWidth=2.5;x.stroke();x.fillStyle='#333';x.font='11px system-ui';x.fillText(b[0],q[0]+10,q[1]-8)}})});
 const n=d.sources[src];$('boardnote').textContent=`filled = GT players; rings = ${src} (tracker IDs are run-scoped, not player identities); trails = last 3 s. ${n?n.not_on_pitch:0} ${src} boxes project outside the pitch (spectators/staff or calibration limit) and are not drawn.`}
let cachedLines=null;
async function players(){const d=await j('/api/players');if(!d.available){$('alltab').innerHTML='<div class="notice">workload table not available</div>';return}
 if(!d.metric_analytics_enabled){$('alltab').innerHTML='<div class="notice">Metric analytics disabled: W1 calibration gate failed. Image-plane views only.</div>'}
 d.rows.forEach(r=>{const o=document.createElement('option');o.value=r.track_id;o.textContent='P'+r.track_id;$('psel').appendChild(o)});
 $('alltab').innerHTML+=table(d.rows);$('psel').oninput=()=>player(+$('psel').value);player(+d.rows[0].track_id)}
async function player(id){const d=await j('/api/player?id='+id);$('heat').innerHTML=d.heatmap?`<img src="${d.heatmap}" style="width:100%">`:'<div class="notice">heatmap not available</div>';
 $('ptab').innerHTML='<b>GT full clip</b>'+table(d.workload?[d.workload]:[])+'<b>Tracker observations of this player (first 60 s)</b>'+table(d.comparison);drawSpeed(d.speed)}
function drawSpeed(s){const c=$('spd'),x=c.getContext('2d'),W=c.width,H=c.height,l=40,b=26;x.clearRect(0,0,W,H);if(!s.length)return;
 const f0=s[0][0],f1=s[s.length-1][0],vm=Math.max(8,...s.map(p=>p[1]));const X=f=>l+(f-f0)/(f1-f0)*(W-l-10),Y=v=>H-b-v/vm*(H-b-10);
 x.strokeStyle='#e3e5e8';x.fillStyle='#666';x.font='11px system-ui';for(let v=0;v<=vm;v+=2){x.beginPath();x.moveTo(l,Y(v));x.lineTo(W-10,Y(v));x.stroke();x.fillText(v,l-18,Y(v)+4)}
 for(let t=0;t<=(f1-f0)/25;t+=30){x.fillText(t+'s',X(f0+t*25)-8,H-8)}
 [5.5,7].forEach(v=>{x.setLineDash([4,4]);x.strokeStyle='#999';x.beginPath();x.moveTo(l,Y(v));x.lineTo(W-10,Y(v));x.stroke();x.setLineDash([])});
 x.strokeStyle='#257de0';x.lineWidth=2;x.beginPath();let prev=null;s.forEach(p=>{if(prev&&p[0]-prev>10){x.stroke();x.beginPath();x.moveTo(X(p[0]),Y(p[1]))}else x.lineTo(X(p[0]),Y(p[1]));prev=p[0]});x.stroke();
 c.onmousemove=e=>{const r=c.getBoundingClientRect(),fx=f0+((e.clientX-r.left)*W/r.width-l)/(W-l-10)*(f1-f0);let best=s[0];s.forEach(p=>{if(Math.abs(p[0]-fx)<Math.abs(best[0]-fx))best=p});const t=$('tip');t.style.display='block';t.style.left=e.clientX+12+'px';t.style.top=e.clientY+12+'px';t.textContent=`t ${(best[0]/25).toFixed(1)} s · ${best[1].toFixed(2)} m/s`};c.onmouseleave=()=>$('tip').style.display='none'}
async function results(){const d=await j('/api/tables');const r=d.smoothing_rule;
 $('tables').innerHTML=`<div class="card"><h2>W1 calibration candidates (65 landmarks, leave-one-out)</h2>${table(d.w1_candidates)}</div>
 <div class="card"><h2>Smoothing sensitivity (GT, full clip)</h2>${r?`<div class="notice">Pre-registered window ${r.preregistered_window} frames ${r.preregistered_passes?'passed':'FAILED'} the plausibility rule ("${esc(r.rule)}"); configured window ${r.configured_window} frames (smallest passing: ${r.smallest_passing_window}).</div>`:''}${table(d.smoothing)}</div>
 <div class="card"><h2>Tracker output vs GT-derived workload (frames 0-1499)</h2>${table(d.pred_vs_gt)}</div>
 <div class="card"><h2>SIMULATED error sensitivity (declared perturbations of GT, not measured tracker output)</h2>${table(d.simulation)}</div>`;
 window._figs=d.figures}
function figs(){setTimeout(()=>{$('figs').innerHTML=(window._figs||[]).map(f=>`<figure><a href="${f.file}" target="_blank"><img loading="lazy" src="${f.file}"></a><figcaption>${esc(f.caption)}</figcaption></figure>`).join('')},400)}
function upstream(){const items=S.upstream||[];if(!items.length){$('up').innerHTML='<div class="notice">No upstream bundle configured.</div>';return}
 const groups={};items.forEach(i=>{(groups[i.owner]=groups[i.owner]||[]).push(i)});
 $('up').innerHTML=Object.entries(groups).map(([o,list])=>`<h3>${esc(o)}</h3><div class="figs">`+list.map(i=>{const b=`<span class="badge ${i.status==='ok'?'ok':i.status==='hash mismatch'?'bad':'na'}">${esc(i.status)}</span>`;
  if(i.status==='ok'&&/\.png$/i.test(i.path))return `<figure><a href="upstream/${i.path}" target="_blank"><img loading="lazy" src="upstream/${i.path}"></a><figcaption>${b} ${esc(i.description||i.path)}<br><span class="muted">${esc(i.source||'')}</span></figcaption></figure>`;
  return `<div class="card">${b} <b>${esc(i.description||i.id)}</b><div class="muted">${esc(i.reason||i.source||'')}</div>${i.status==='ok'&&i.path?`<a href="upstream/${i.path}" target="_blank">open</a>`:''}</div>`}).join('')+'</div>').join('')}
function prov(){$('prov').innerHTML=`<p>Run <b>${esc(S.run_id)}</b>, git ${esc(S.git_commit)}, ${S.verified.ok}/${S.verified.total} run artifacts verified by SHA-256 at start-up.</p>`+
 (S.problems.length?`<div class="notice">${S.problems.map(esc).join('<br>')}</div>`:'<span class="badge ok">no problems</span>')+
 `<p>Demo video: ${S.demo_video?`<a href="${S.demo_video}" target="_blank">synchronised video + tactical board (mp4)</a>`:'not available'}</p>`+
 `<p>Historical GUIs are unchanged: ${esc((S.legacy_gui||{}).note||'')}</p>`}
async function boot(){const r=await j('/api/status');cachedLines=r.pitch_lines||[];init()}
boot();
</script></body></html>"""
