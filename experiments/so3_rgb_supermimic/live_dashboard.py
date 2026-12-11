"""Standalone live HTTP dashboard for so3_rgb_supermimic pretraining and RL JSONL logs."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HERE = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = HERE / "runs"


def _tail_jsonl(path: Path, limit: int = 2000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows[-limit:]


def discover_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return runs
    for sub in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sub.is_dir():
            continue
        for fname, kind in (("pretrain_log.jsonl", "pretrain"), ("log.jsonl", "stage1_rl")):
            fp = sub / fname
            if fp.exists():
                rows = _tail_jsonl(fp)
                runs.append(
                    {
                        "name": sub.name,
                        "kind": kind,
                        "path": str(fp),
                        "mtime": fp.stat().st_mtime,
                        "count": len(rows),
                        "latest": rows[-1] if rows else {},
                        "rows": rows,
                    }
                )
    return runs


_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SO(3) RGB SuperMimic 实时训练看板</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --sub:#8b949e; --ac:#58a6ff; --ok:#3fb950; --warn:#d29922; }
  body { margin:0; padding:18px 22px; background:var(--bg); color:var(--tx); font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; }
  header { display:flex; align-items:center; justify-content:space-between; margin-bottom:16px; border-bottom:1px solid var(--bd); padding-bottom:12px; }
  h1 { margin:0; font-size:18px; }
  .pill { background:var(--card); border:1px solid var(--bd); border-radius:999px; padding:4px 12px; font-size:12px; color:var(--sub); }
  .tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  .tab { cursor:pointer; background:var(--card); border:1px solid var(--bd); color:var(--tx); border-radius:8px; padding:6px 12px; font-size:13px; }
  .tab.active { border-color:var(--ac); color:var(--ac); font-weight:600; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px,1fr)); gap:10px; margin-bottom:14px; }
  .kpi { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:10px 12px; }
  .kpi .k { font-size:12px; color:var(--sub); }
  .kpi .v { font-size:18px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px,1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px; }
  .card h3 { margin:0 0 8px 0; font-size:13px; color:var(--sub); display:flex; justify-content:space-between; }
  canvas { width:100%; height:180px; display:block; }
</style>
</head>
<body>
<header>
  <h1>SO(3) + D405 RGB SuperMimic 实时监控</h1>
  <div class="pill" id="status">加载中...</div>
</header>
<div class="tabs" id="tabs"></div>
<div class="kpis" id="kpis"></div>
<div class="grid" id="charts"></div>
<script>
let activeRun = null;
const PRETRAIN_CHARTS = [
  { key:"val_rot_deg", title:"验证集平均 SO(3) 误差 (deg)", color:"#58a6ff", target:8.0 },
  { key:"val_rot_median_deg", title:"验证集中位 SO(3) 误差 (deg)", color:"#3fb950", target:8.0 },
  { key:"val_rot_p90_deg", title:"验证集 P90 SO(3) 误差 (deg)", color:"#f0883e" },
  { key:"val_pos_mm", title:"验证集位置误差 (mm)", color:"#d29922" },
  { key:"train_loss", title:"训练 Loss", color:"#bc8cff" },
  { key:"z_std", title:"Latent z_std (防塌缩)", color:"#39c5cf" },
];
const RL_CHARTS = [
  { key:"J", title:"脑补回报 J", color:"#58a6ff" },
  { key:"surv", title:"存活率 surv", color:"#3fb950" },
  { key:"ema_goals_per_env_min", title:"Goals / env / min", color:"#d29922" },
  { key:"ema_drops_per_env_min", title:"Drops / env / min", color:"#f85149" },
  { key:"l_wm", title:"World Model Loss", color:"#bc8cff" },
  { key:"vis_mse_loss", title:"Vision Align MSE (L_vis)", color:"#39c5cf" },
  { key:"vis_skill_score", title:"DeltaVis Skill Score", color:"#79c0ff" },
  { key:"collect_fps", title:"真实采集 FPS", color:"#56d364" },
];

function fmt(v) {
  if (typeof v !== "number") return String(v ?? "-");
  if (Math.abs(v) >= 100) return v.toFixed(1);
  if (Math.abs(v) >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

function drawChart(canvas, rows, spec) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 360, h = canvas.clientHeight || 180;
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const vals = rows.map(r => r[spec.key]).filter(v => typeof v === "number" && isFinite(v));
  if (!vals.length) {
    ctx.fillStyle = "#8b949e"; ctx.fillText("暂无数据", 14, 24);
    return;
  }
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (spec.target !== undefined) lo = Math.min(lo, spec.target);
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const padL = 44, padR = 10, padT = 10, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = "#21262d"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = "#8b949e"; ctx.font = "11px monospace";
    ctx.fillText(fmt(hi - ((hi - lo) * i) / 4), 4, y + 4);
  }
  if (spec.target !== undefined && spec.target >= lo && spec.target <= hi) {
    const ty = padT + ph * (1 - (spec.target - lo) / (hi - lo));
    ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = "#3fb950";
    ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(w - padR, ty); ctx.stroke();
    ctx.restore();
  }
  ctx.strokeStyle = spec.color; ctx.lineWidth = 2; ctx.beginPath();
  vals.forEach((v, i) => {
    const x = padL + (vals.length === 1 ? pw / 2 : (pw * i) / (vals.length - 1));
    const y = padT + ph * (1 - (v - lo) / (hi - lo));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

async function refresh() {
  const res = await fetch("/api/runs");
  const data = await res.json();
  const runs = data.runs || [];
  document.getElementById("status").textContent = `${runs.length} 个实验 | 刷新于 ${new Date().toLocaleTimeString()}`;
  if (!runs.length) {
    document.getElementById("tabs").innerHTML = "";
    document.getElementById("kpis").innerHTML = "<div class='kpi'><div class='k'>提示</div><div class='v'>runs/ 目录下暂无日志</div></div>";
    document.getElementById("charts").innerHTML = "";
    return;
  }
  if (!activeRun || !runs.some(r => `${r.name}:${r.kind}` === activeRun)) {
    activeRun = `${runs[0].name}:${runs[0].kind}`;
  }
  const tabsEl = document.getElementById("tabs");
  tabsEl.innerHTML = "";
  runs.forEach(r => {
    const id = `${r.name}:${r.kind}`;
    const btn = document.createElement("button");
    btn.className = "tab" + (id === activeRun ? " active" : "");
    btn.textContent = `${r.name} (${r.kind === "pretrain" ? "E_vis 预训练" : "Stage1 RL"} · ${r.count}条)`;
    btn.onclick = () => { activeRun = id; refresh(); };
    tabsEl.appendChild(btn);
  });

  const cur = runs.find(r => `${r.name}:${r.kind}` === activeRun) || runs[0];
  const latest = cur.latest || {};
  const keys = cur.kind === "pretrain"
    ? ["epoch","val_rot_deg","val_rot_median_deg","val_rot_p90_deg","val_pos_mm","val_w_err","z_std","train_loss"]
    : ["update","actor_updates","curr_max_angle_deg","J","surv","ema_goals_per_env_min","ema_drops_per_env_min","l_wm","vis_mse_loss","vis_skill_score","collect_fps","vram_peak_gb"];
  document.getElementById("kpis").innerHTML = keys.filter(k => k in latest).map(k =>
    `<div class="kpi"><div class="k">${k}</div><div class="v">${fmt(latest[k])}</div></div>`
  ).join("");

  const specs = cur.kind === "pretrain" ? PRETRAIN_CHARTS : RL_CHARTS;
  const grid = document.getElementById("charts");
  grid.innerHTML = "";
  specs.forEach(spec => {
    const val = latest[spec.key];
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<h3><span>${spec.title}</span><span>${fmt(val)}</span></h3><canvas></canvas>`;
    grid.appendChild(card);
    drawChart(card.querySelector("canvas"), cur.rows || [], spec);
  });
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def make_handler(runs_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/runs":
                body = json.dumps({"runs": discover_runs(runs_dir)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            body = _HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_handler(args.runs_dir))
    print(f"[live_dashboard] serving {args.runs_dir} at http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
