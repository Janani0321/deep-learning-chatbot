from typing import List

def to_mindmap_dot(lines: List[str], root: str = "Topic") -> str:
    dot = ["digraph G {", "rankdir=LR;", "node [shape=box, style=rounded];"] 
    seen = set()
    for ln in lines:
        if "->" in ln:
            a, b = [x.strip() for x in ln.split("->", 1)]
            edge = f'"{a}" -> "{b}"'
            if edge not in seen:
                dot.append(edge + ";")
                seen.add(edge)
    if len(seen) == 0 and root:
        dot.append(f'"{root}";')
    dot.append("}")
    return "\n".join(dot)

def to_flowchart_dot(steps: List[str]) -> str:
    dot = ["digraph G {", "rankdir=TB;", "node [shape=rectangle];"] 
    ids = []
    for i, s in enumerate(steps):
        nid = f"S{i+1}"
        ids.append(nid)
        label = s.strip().replace('"', "'")
        dot.append(f'{nid} [label="{label}"];')

    for a, b in zip(ids, ids[1:]):
        dot.append(f"{a} -> {b};")
    dot.append("}")
    return "\n".join(dot)
