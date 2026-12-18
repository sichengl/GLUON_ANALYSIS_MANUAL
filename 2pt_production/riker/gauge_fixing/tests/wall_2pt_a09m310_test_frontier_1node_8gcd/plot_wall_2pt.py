"""Write the portable, offline a09m310 wall-source report using NumPy and SVG."""

import math
from pathlib import Path

import numpy as np


# Keys, labels and colours stay fixed even when the optional OVR run is absent.
STYLE = {
    "raw": ("原始场", "#465f88", "2 5"),
    "glu": ("GLU", "#006c5c", "none"),
    "ovr": ("QUDA OVR", "#b44716", "8 4"),
}


def _number(v, digits=5):
    return format(v, f".{digits}g") if np.isfinite(v) else "—"


def _difference(a, b):
    """Signed symmetric percent difference. Two zeros leave a gap in the curve."""
    denom = np.abs(a) + np.abs(b)
    return 200 * np.divide(a - b, denom, where=denom > 0, out=np.full_like(a, np.nan))


def _axis(values, allow_log):
    valid = values[np.isfinite(values)]
    lo, hi = (float(valid.min()), float(valid.max())) if valid.size else (0., 0.)
    if allow_log and lo > 0 and math.log10(hi) - math.log10(lo) >= 1:
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        ticks = [(i, f"1e{i}") for i in range(a, b + 1, max(1, math.ceil((b-a)/5)))]
        return math.log10, a - 0.12, b + 0.12, ticks, "对数轴"

    # Linear plots retain all signed and zero values. Always include the origin.
    lo, hi = min(lo, 0.), max(hi, 0.)
    if lo == hi:
        hi = 1.
    target = (hi - lo) / 4
    base = 10. ** math.floor(math.log10(target))
    step = next(s * base for s in (1, 2, 2.5, 5, 10) if s * base >= target)
    a, b = math.floor(lo / step), math.ceil(hi / step)
    ticks = [(i * step, _number(i * step, 4)) for i in range(a, b + 1)]
    return float, (a - 0.1)*step, (b + 0.1)*step, ticks, "线性轴"


def _chart(title, note, series, *, wide=False, log=True, x_label="Δt", labels=None):
    """Draw one chart. Columns expose the actual values as native SVG tooltips."""
    n = len(next(iter(series.values())))
    transform, low, high, ticks, scale = _axis(np.concatenate(list(series.values())), log)
    width, height = (1020, 300) if wide else (502, 265)
    left, right, top, bottom = 82, width - 20, 14, height - 48
    dx = (right - left) / (n - 1)
    names = labels or {case: STYLE[case][0] for case in series}

    def y(value):
        return bottom - (value - low) / (high - low) * (bottom - top)

    legend, svg = [], []
    for case in series:
        _, color, dash = STYLE[case]
        legend.append(f'<span><svg width="31" height="12" aria-hidden="true">'
                      f'<path d="M1 6 H30" stroke="{color}" stroke-width="3" '
                      f'stroke-dasharray="{dash}"/></svg>{names[case]}</span>')
    svg.append(f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" role="img" '
               f'viewBox="0 0 {width} {height}" aria-label="{title}"><title>{title}</title>')
    for v, label in ticks:
        yy = y(v)
        rule = "#a3b1bd" if scale == "线性轴" and v == 0 else "#dfe5ec"
        svg.append(f'<path d="M{left} {yy:.2f}H{right}" stroke="{rule}"/>'
                   f'<text x="{left - 9}" y="{yy + 4:.2f}" text-anchor="end">{label}</text>')
    for i in [*range(0, n - 1, n // (8 if wide else 4)), n - 1]:
        xx = left + i * dx
        svg.append(f'<path d="M{xx:.2f} {top}V{bottom}" stroke="#e9eef2"/>'
                   f'<text x="{xx:.2f}" y="{bottom + 19}" text-anchor="middle">{i}</text>')
    svg.append(f'<text x="{(left + right)/2}" y="{height - 6}" text-anchor="middle">'
               f'{x_label}（格点）</text>')
    # Draw the solid line first so overlapping dashed and dotted traces remain visible.
    for case in ("glu", "ovr", "raw"):
        if case not in series:
            continue
        _, color, dash = STYLE[case]
        path, markers = [], []
        op = "M"
        for i, v in enumerate(series[case]):
            if not np.isfinite(v):
                op = "M"
                continue
            xx, yy = left + i * dx, y(transform(v))
            path.append(f"{op}{xx:.2f} {yy:.2f}")
            if op == "M" or i == n - 1 or not np.isfinite(series[case][i + 1]):
                markers.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="2" fill="{color}"/>')
            op = "L"
        if path:
            svg.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" '
                       f'stroke-width="2.2" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
            svg.extend(markers)
    for i in range(n):
        text = [f"{x_label} = {i}"] + [f"{names[k]}  {_number(v[i], 9)}" for k, v in series.items()]
        svg.append(f'<rect class="probe" x="{left + (i-.5)*dx:.2f}" y="{top}" '
                   f'width="{dx:.2f}" height="{bottom-top}"><title>' + "\n".join(text) + '</title></rect>')
    svg.append("</svg>")
    return (f'<figure class="{"wide" if wide else "small"}"><h2>{title}</h2>'
            f'<p>{note} · {scale}</p><div class="legend">{"".join(legend)}</div>'
            f'<div class="scroll">{"".join(svg)}</div></figure>')


def _table(columns, rows):
    header = "".join(f'<th scope="col">{v}</th>' for v in columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


_CSS = """
*{box-sizing:border-box} body{margin:0;color:#132e3d;background:#f4f6f8;
 font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:auto;padding:32px 20px}
header{padding:0 2px 18px;border-top:4px solid #006c5c}
header strong{display:block;font-size:14px;color:#006c5c;margin-top:16px}
h1,h2,p,figure{margin:0} h1{font-size:clamp(24px,3vw,32px);line-height:1.35;margin:5px 0 10px}
h2,summary{font-size:18px;font-weight:650}p,footer{color:#435868;font-size:14px;margin-top:5px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
figure,section,details{background:white;border:1px solid #dce4eb;padding:18px;border-radius:8px;
 min-width:0;break-inside:avoid} section,details,footer{margin-top:16px}.wide{grid-column:1/-1}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0 5px;font-size:14px}
.legend span{display:flex;align-items:center;gap:6px}
.scroll{overflow-x:auto}.plot{display:block;width:100%;min-width:400px}.wide .plot{min-width:740px}
text{font-size:13px;fill:#364d5e;font-variant-numeric:tabular-nums}
.probe{fill:transparent}.probe:hover{fill:#223d5714;cursor:crosshair}
summary{cursor:pointer}table{border-collapse:collapse;width:100%;margin-top:12px;font-size:14px}
td,th{text-align:right;padding:8px 10px;white-space:nowrap;border-bottom:1px solid #e4ebf1;
 font-variant-numeric:tabular-nums} th{background:#edf3f6;font-weight:600}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#f4faf8}
@media(max-width:820px){.grid{grid-template-columns:100%}main{padding:16px 10px}figure,section,details{padding:12px}}
@media print{body{background:white}main{padding:0}.plot,.wide .plot{min-width:0}details{display:none}}
"""


def render(folder: Path, results):
    """Generate report.html for raw + GLU and optionally QUDA OVR."""
    if set(results) not in ({"raw", "glu"}, set(STYLE)):
        raise ValueError("expected raw, glu and optionally ovr")
    cases = [k for k in STYLE if k in results]

    def column(key):
        values = {}
        for case in cases:
            data = np.asarray(results[case][key])
            if data.shape != (96,) or not np.isfinite(data).all():
                raise ValueError(f"{case}.{key} must have 96 finite observations")
            if key == "theta_t" and (data.real < 0).any():
                raise ValueError(f"{case}.theta_t contains negative values")
            values[case] = data.real.astype(np.float64)
        return values

    wl, ww, proton, point, theta = map(column, ("pion_wl", "pion_ww", "proton_wl", "pion_point", "theta_t"))
    baseline = "ovr" if "ovr" in cases else "raw"
    ref = STYLE[baseline][0]
    difference = _difference(wl["glu"], wl[baseline])
    control = {k: point[k] - point["raw"] for k in cases if k != "raw"}
    figures = [
        _chart("π 两点函数 · 壁源与局域汇（WL）", "逐点取模平方，再对空间求和", wl, wide=True),
        _chart(f"π WL 相对差（%） · GLU 与{ref}", "纵轴为 200 × (A − B) / (|A| + |B|)，两者同为零时留空",
               {"glu": difference}, wide=True, log=False, labels={"glu": f"A = GLU，B = {ref}"}),
        _chart("π 两点函数 · 壁源与壁汇（WW）", "先对空间求和，再取模平方", ww),
        _chart("质子两点函数 · 壁源与局域汇", "正宇称投影的实部，Δt 取 0 至 47",
               {k: v[:48] for k, v in proton.items()}),
        _chart("逐时间片库仑规范残差 θ(t)", "HYP 前，用空间链直接计算，未作傅里叶预条件",
               theta, x_label="t"),
        _chart("π 点源对照 · 与原始场的差", "原点点源与局域汇，逐点取模平方后对空间求和",
               control, log=False, labels={k: f"{STYLE[k][0]} − 原始场" for k in control}),
    ]
    metrics = _table(
        ["规范场", "平均 θ", "最大 θ", "最大值所在 t", "WL(0)", "WL(12)", "WL(48)", "点源最大绝对差"],
        ([STYLE[k][0], _number(theta[k].mean()), _number(theta[k].max()), theta[k].argmax(),
          *[_number(wl[k][t]) for t in (0, 12, 48)],
          _number(np.abs(control[k]).max()) if k in control else "基准"] for k in cases),
    )
    samples = _table(
        ["t", *[f"WL · {STYLE[k][0]}" for k in cases], "相对差 (%)", *[f"θ · {STYLE[k][0]}" for k in cases]],
        ([t, *[_number(wl[k][t], 9) for k in cases], _number(difference[t], 6),
          *[_number(theta[k][t], 9) for k in cases]] for t in range(96)),
    )
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>壁源两点函数对照 · a09m310 · cfg 204</title><style>{_CSS}</style></head>
<body><main><header><strong>单构型对照　milca09m310_32c96 · stream e · cfg 204</strong>
<h1>库仑规范固定与壁源两点函数</h1>
<p>32³ × 96　·　t₀ = 0　·　p = 0　·　两点函数未归一化，保留原始时间顺序。</p>
<p>将指针停在图上可查看该时间片的数值。这里只比较同一构型，无法据此判断系综差异是否显著。</p></header>
<div class="grid">{''.join(figures)}</div>
<section><h2>关键数值</h2>{metrics}</section>
<details><summary>查看全部 96 个时间片的 π WL 与 θ</summary>
<p>相对差沿用第二幅图的定义，A 为 GLU，B 为{ref}。破折号表示两者同为零。</p>{samples}</details>
</main></body></html>"""
    target = Path(folder) / "report.html"
    target.write_text(page, encoding="utf-8")
    return target
