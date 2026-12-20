"""Draw the vault's notes and links as a map. Standard library only.

usage: build_map.py <vault> <output folder>
Writes map.svg (shown in the README) and index.html (the interactive map).
"""
import json, math, os, re, sys
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote

ROOT_NOTE = "MOC.md"                     # level 0: the center
HUB_FOLDERS = ["Concepts"]               # level 1: the inner ring
SKIP = {"README.md"}                     # not shown
SKIP_FOLDERS = {"Templates"}
REPO = os.environ.get("GITHUB_REPOSITORY", "tawsif76/AI_Atlas")
BRANCH = os.environ.get("GITHUB_REF_NAME", "main")

BG, TEXT, MUTED = "#1b1c22", "#e6e6ea", "#9a9aa5"
ROOT_COLOR, HUB_COLOR = "#f5b83d", "#a78bfa"
TOPIC_COLORS = ["#4c9bf5", "#2dbd9b", "#f0719b", "#f08a4b", "#8bc34a", "#4dc4d9"]


def read_vault(vault):
    """Return notes and the links between them."""
    notes = {}
    for f in sorted(vault.rglob("*.md")):
        rel = f.relative_to(vault)
        if any(p.startswith(".") or p == "_site" for p in rel.parts):
            continue
        if rel.as_posix() in SKIP or rel.parts[0] in SKIP_FOLDERS:
            continue
        notes[rel.as_posix()] = f.read_text(encoding="utf-8")
    by_name = {Path(p).stem.lower(): p for p in notes}
    links = set()
    for path, text in notes.items():
        text = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)
        targets = []
        for raw in re.findall(r"\]\(<?([^)<>]+\.md)(?:#[^)<>]*)?>?\)", text):
            if "://" not in raw:
                joined = os.path.normpath(os.path.join(os.path.dirname(path), unquote(raw)))
                targets.append(Path(joined).as_posix())
        for raw in re.findall(r"\[\[([^\]|#\\]+)", text):      # wikilinks work too
            targets.append(by_name.get(Path(raw.strip()).name.removesuffix(".md").lower()))
        for t in targets:
            if t in notes and t != path:
                links.add(tuple(sorted((path, t))))
    return list(notes), sorted(links)


def folder(path):
    return path.split("/")[0] if "/" in path else ""


def build(paths, links):
    """Give each note a level, a color, a size and a start position."""
    topics = sorted({folder(p) for p in paths} - set(HUB_FOLDERS) - {""},
                    key=lambda t: (-sum(folder(p) == t for p in paths), t))
    color = {t: TOPIC_COLORS[i % len(TOPIC_COLORS)] for i, t in enumerate(topics)}
    degree = {p: 0 for p in paths}
    for a, b in links:
        degree[a] += 1
        degree[b] += 1
    root = ROOT_NOTE if ROOT_NOTE in paths else None
    hubs = [p for p in paths if folder(p) in HUB_FOLDERS]
    outer = sorted((p for p in paths if p != root and p not in hubs),
                   key=lambda p: (topics.index(folder(p)) if folder(p) in topics else 99, p))
    grow = max(1, len(outer) / 13) ** 0.75          # more notes, larger canvas
    w, h = round(1200 * grow), round(820 * grow)
    nodes = {}
    for level, ring in ((0, [root] if root else []), (1, hubs), (2, outer)):
        for i, p in enumerate(ring):
            angle = 2 * math.pi * i / len(ring) - math.pi / 2 + (0.5 if level == 1 else 0)
            radius = (0, 0.42, 1.0)[level]
            f = folder(p)
            r = (26, 17, 11)[level] + min(8, degree[p] * 0.5)
            size = (20, 17, 15)[level]
            lines = wrap(Path(p).stem)
            cos, sin = math.cos(angle), math.sin(angle)
            # names go below the note, or outside the ring for outer notes
            side = 0 if level < 2 or abs(cos) < 0.3 else math.copysign(1, cos)
            gap = (len(lines) - 1) * size * 1.2
            if side:
                dx, dy = side * (r + 13), size * 0.35 - gap / 2
            elif level == 2 and sin < 0:
                dx, dy = 0, -r - 14 - gap
            else:
                dx, dy = 0, r + 12 + size
            nodes[p] = dict(
                id=p, lines=lines, level=level, size=size, dx=dx, dy=dy,
                anchor=("middle", "start", "end")[int(side)],
                group=f or ("Start here" if p == root else "Notes"),
                color=ROOT_COLOR if level == 0 else HUB_COLOR if level == 1 else color.get(f, MUTED),
                r=r,
                x=w / 2 + cos * radius * (w / 2 - 205),
                y=h / 2 + 10 + sin * radius * (h / 2 - 100),
            )
    return list(nodes.values()), w, h


def wrap(label, width=22):
    lines = [""]
    for word in label.split():
        if lines[-1] and len(lines[-1]) + len(word) + 1 > width:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return lines


def legend(nodes):
    seen = {}
    for n in nodes:
        seen.setdefault(n["group"], n["color"])
    return list(seen.items())


def svg(nodes, links, W, H):
    at = {n["id"]: n for n in nodes}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="Map of {len(nodes)} notes and {len(links)} links" '
           'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
           f'<rect width="{W}" height="{H}" rx="18" fill="{BG}"/>']
    for a, b in links:
        a, b = at[a], at[b]
        if a["level"] > b["level"]:
            a, b = b, a
        mx, my = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
        cx, cy = mx + (W / 2 - mx) * 0.22, my + (H / 2 - my) * 0.22
        color = b["color"] if a["level"] == 0 else a["color"]
        out.append(f'<path d="M{a["x"]:.1f} {a["y"]:.1f}Q{cx:.1f} {cy:.1f} {b["x"]:.1f} {b["y"]:.1f}" '
                   f'fill="none" stroke="{color}" stroke-width="1.3" stroke-opacity="0.32"/>')
    for n in nodes:
        out.append(f'<circle cx="{n["x"]:.1f}" cy="{n["y"]:.1f}" r="{n["r"] + 7:.1f}" fill="{n["color"]}" fill-opacity="0.16"/>'
                   f'<circle cx="{n["x"]:.1f}" cy="{n["y"]:.1f}" r="{n["r"]:.1f}" fill="{n["color"]}" stroke="{BG}" stroke-width="2"/>')
    for n in nodes:
        size = n["size"]
        for i, line in enumerate(n["lines"]):
            out.append(f'<text x="{n["x"] + n["dx"]:.1f}" y="{n["y"] + n["dy"] + i * size * 1.2:.1f}" '
                       f'text-anchor="{n["anchor"]}" font-size="{size}" '
                       f'font-weight="{600 if n["level"] < 2 else 400}" fill="{TEXT}" stroke="{BG}" stroke-width="4" '
                       f'paint-order="stroke" stroke-linejoin="round">{escape(line)}</text>')
    for i, (name, color) in enumerate(legend(nodes)):
        y = 34 + i * 25
        out.append(f'<circle cx="32" cy="{y}" r="6" fill="{color}"/>'
                   f'<text x="46" y="{y + 5}" font-size="14" fill="{MUTED}">{escape(name)}</text>')
    out.append(f'<text x="{W - 26}" y="{H - 22}" text-anchor="end" font-size="13" fill="{MUTED}">'
               f'{len(nodes)} notes · {len(links)} links</text></svg>')
    return "\n".join(out)


def page(nodes, links, W, H):
    data = dict(nodes=nodes, links=links, legend=legend(nodes), w=W, h=H,
                base=f"https://github.com/{REPO}/blob/{quote(BRANCH)}/")
    template = (Path(__file__).parent / "map_template.html").read_text(encoding="utf-8")
    return template.replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c"))


def main():
    vault, out = Path(sys.argv[1]), Path(sys.argv[2])
    paths, links = read_vault(vault)
    nodes, w, h = build(paths, links)
    out.mkdir(parents=True, exist_ok=True)
    (out / "map.svg").write_text(svg(nodes, links, w, h), encoding="utf-8")
    (out / "index.html").write_text(page(nodes, links, w, h), encoding="utf-8")
    print(f"{len(nodes)} notes, {len(links)} links")


if __name__ == "__main__":
    main()
