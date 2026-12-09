"""Generate docs/img/benchmark-results.svg from verified 2026-12-09 multi-VLM benchmark numbers."""

from __future__ import annotations

from pathlib import Path

OUT = Path("docs/img/benchmark-results.svg")

ACC_ROWS = [
    ("Local A (48 Q)", 91.7, 89.6),
    ("Local B memory (30 Q)", 86.7, 96.7),
    ("Local C loc+bbox (10 Q)", 100.0, 100.0),
    ("StreamingBench (100 Q)", 55.0, 67.0),
]

FPS_ROWS = [
    ("StreamingBench (1 Q/frame)", 5.585, 0.620),
    ("Local A (4 Q/frame)", 1.387, 0.560),
    ("Local B memory", 1.259, 0.323),
    ("Local C loc+bbox", 1.381, 0.236),
]


def render_svg() -> str:
    w, h = 920, 340
    c_2b = "#0891b2"
    c_12b = "#6366f1"
    bg = "#ffffff"
    ink = "#111827"
    muted = "#6b7280"
    grid = "#e5e7eb"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="tuitella accuracy and throughput comparison between LFM3-VL-2B and Gemma-4-12B">',
        f'<rect width="{w}" height="{h}" fill="{bg}" rx="8"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}</style>',
        # Title & legend
        f'<text x="24" y="30" font-size="16" font-weight="700" fill="{ink}">tuitella v0.1.0 — Apple Silicon 24 GB (max_size=448)</text>',
        f'<rect x="520" y="18" width="12" height="12" rx="2" fill="{c_2b}"/>',
        f'<text x="538" y="29" font-size="12" fill="{ink}">LFM3-VL-2B-Q4_K_M (1.4 GB)</text>',
        f'<rect x="720" y="18" width="12" height="12" rx="2" fill="{c_12b}"/>',
        f'<text x="738" y="29" font-size="12" fill="{ink}">Gemma-4-12B-QAT (6.7 GB)</text>',
        # Panel headers
        f'<text x="24" y="64" font-size="13" font-weight="600" fill="{muted}">Accuracy (%)</text>',
        f'<text x="488" y="64" font-size="13" font-weight="600" fill="{muted}">Throughput (FPS)</text>',
    ]

    # Left panel: Accuracy (0..100%)
    lx0, lw = 186, 235
    for tick in (0, 25, 50, 75, 100):
        tx = lx0 + (tick / 100.0) * lw
        parts.append(f'<line x1="{tx:.1f}" y1="76" x2="{tx:.1f}" y2="296" stroke="{grid}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="314" font-size="11" fill="{muted}" text-anchor="middle">{tick}%</text>')

    for idx, (label, v2, v12) in enumerate(ACC_ROWS):
        y = 88 + idx * 54
        parts.append(f'<text x="{lx0 - 10}" y="{y + 21}" font-size="12" fill="{ink}" text-anchor="end">{label}</text>')
        w2 = (v2 / 100.0) * lw
        w12 = (v12 / 100.0) * lw
        parts.append(f'<rect x="{lx0}" y="{y}" width="{w2:.1f}" height="15" rx="3" fill="{c_2b}"/>')
        parts.append(f'<text x="{lx0 + w2 + 5:.1f}" y="{y + 12}" font-size="11" font-weight="600" fill="{ink}">{v2:.1f}%</text>')
        parts.append(f'<rect x="{lx0}" y="{y + 18}" width="{w12:.1f}" height="15" rx="3" fill="{c_12b}"/>')
        parts.append(f'<text x="{lx0 + w12 + 5:.1f}" y="{y + 30}" font-size="11" font-weight="600" fill="{ink}">{v12:.1f}%</text>')

    # Right panel: FPS (0..6 FPS)
    rx0, rw, max_fps = 656, 215, 6.0
    for tick in (0, 2, 4, 6):
        tx = rx0 + (tick / max_fps) * rw
        parts.append(f'<line x1="{tx:.1f}" y1="76" x2="{tx:.1f}" y2="296" stroke="{grid}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="314" font-size="11" fill="{muted}" text-anchor="middle">{tick} FPS</text>')

    for idx, (label, f2, f12) in enumerate(FPS_ROWS):
        y = 88 + idx * 54
        parts.append(f'<text x="{rx0 - 10}" y="{y + 21}" font-size="12" fill="{ink}" text-anchor="end">{label}</text>')
        w2 = (f2 / max_fps) * rw
        w12 = (f12 / max_fps) * rw
        parts.append(f'<rect x="{rx0}" y="{y}" width="{w2:.1f}" height="15" rx="3" fill="{c_2b}"/>')
        parts.append(f'<text x="{rx0 + w2 + 5:.1f}" y="{y + 12}" font-size="11" font-weight="600" fill="{ink}">{f2:.2f}</text>')
        parts.append(f'<rect x="{rx0}" y="{y + 18}" width="{w12:.1f}" height="15" rx="3" fill="{c_12b}"/>')
        parts.append(f'<text x="{rx0 + w12 + 5:.1f}" y="{y + 30}" font-size="11" font-weight="600" fill="{ink}">{f12:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
