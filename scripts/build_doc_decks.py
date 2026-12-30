"""Turn the written documents into PowerPoint files with the design of the milestone decks.

The Markdown files in documentation/ stay the single source of the text; every heading becomes a slide and long
sections continue on the next one. Usage: python scripts/build_doc_decks.py [template.pptx]
"""
import io
import math
import re
import sys
from pathlib import Path

import _common  # noqa: F401
from deck_kit import ROSE, SLATE, TEAL, Deck, L, W

from src.config import ROOT

DOCS, OUT = ROOT / "documentation", ROOT / "presentations"
# file, output, eyebrow, cover title, cover subtitle
FILES = [
    ("TESTING_REPORT.md", "Testing_Report.pptx", "Milestone 3", "Testing Report", "Automated tests, model validation and error analysis"),
    ("VERSION_HISTORY.md", "Version_History.pptx", "Milestone 3", "Version History", "What changed from the proposal to the final version"),
    ("REQUIREMENTS_TRACEABILITY.md", "Requirements_Traceability.pptx", "Milestones 3 and 4", "Requirements Traceability", "Where each requirement is met and tested"),
    ("ORAL_DEFENCE_GUIDE.md", "Oral_Defence_Guide.pptx", "Milestone 4", "Oral Defence Guide", "Questions, answers and the demo script"),
    ("REFLECTION_REPORT.md", "Reflection_Report.pptx", "Milestone 4", "Reflection Report", "Project facts, and a personal page for each member"),
    ("PEER_SELF_EVALUATION.md", "Peer_Self_Evaluation.pptx", "Milestone 4", "Peer and Self-Evaluation", "Blank forms, completed personally by each member"),
]
MEMBERS = 5  # personal forms are repeated once per member
TOP, BOTTOM, GAP = 1.62, 6.85, 0.2
SIZE, LINE, CHAR = 13, 0.235, 0.088  # points, line height and average character width in inches


def deck_names(md):
    """Point to the PowerPoint version of each document instead of the Markdown source."""
    md = re.sub(r"`M3_DOCUMENTATION\.md`, (?=`M3_Documentation\.pptx`)", "", md)
    md = re.sub(r"M([34])_DOCUMENTATION\.md`(, section \d+| \d to \d)?", r"M\1_Documentation.pptx`", md)
    md = md.replace("Sections 1 to 7 summarise project facts. Section 8 is for", "The first slides summarise project facts. The last ones are for")
    for source, target, *_ in FILES:
        md = md.replace(source, target)
    return md


def merge_short(pages):
    """Two neighbouring sections of a few sentences share one slide, each in its own panel."""
    out = []
    for name, blocks in pages:
        short = len(blocks) < 4 and all(b[0] == "text" for b in blocks)
        if short and out and out[-1][2] and len(out[-1][0] + name) < 76:
            out[-1] = (f"{out[-1][0]} · {name}", out[-1][1] + [["list", [b[1] for b in blocks], name]], False)
        else:
            out.append((name, [["list", [b[1] for b in blocks], name]] if short else blocks, short))
    return [p[:2] for p in out]


def runs(text):
    """Markdown bold to the run format of deck_kit; code marks are dropped."""
    text = text.replace("`", "")
    parts = [f"**{p}" if i % 2 else p for i, p in enumerate(text.split("**")) if p]
    return tuple(parts) or ("",)


def plain(text):
    return text.replace("`", "").replace("**", "")


def lines_for(text, width):
    return max(1, math.ceil(len(plain(text)) * CHAR / width))


def parse(md):
    """Return (level, title, blocks); a block is [table, head, rows], [list, items] or [text, paragraph]."""
    sections, block = [], None
    for line in md.splitlines():
        head = re.match(r"(#+) (.*)", line)
        if head:
            sections.append((len(head[1]), head[2], []))
            block = None
        elif not line.strip():
            block = None
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip()[1:-1].split("|")]
            if block is None or block[0] != "table":
                block = ["table", cells, []]
                sections[-1][2].append(block)
            elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
                block[2].append(cells)
        elif re.match(r"(- |\d+\. )", line):
            if block is None or block[0] != "list":
                block = ["list", []]
                sections[-1][2].append(block)
            block[1].append(re.sub(r"^(- |\d+\. )", "", line))
        else:
            sections[-1][2].append(["text", line])
            block = None
    return sections


def group(blocks):
    """Join a bold label with its list, collect questions into one table and blanks into form fields."""
    out = []
    for b in blocks:
        last = out[-1] if out else None
        qa = b[0] == "text" and re.match(r"\*\*(.+?\?)\*\* (.+)", b[1])
        if "____" in str(b[1]):
            fields = [re.sub(r"_{3,}", "", plain(t)).strip() for t in (b[1] if b[0] == "list" else [b[1]])]
            if last and last[0] == "form":
                last[1] += fields
            else:
                out.append(["form", fields])
        elif qa:
            if not (last and last[0] == "table" and last[1] == ["Question", "Answer"]):
                out.append(["table", ["Question", "Answer"], []])
            out[-1][2].append([qa[1], qa[2]])
        elif b[0] == "list" and last and last[0] == "text" and re.fullmatch(r"\*\*[^*]+\*\*", last[1]):
            out[-1] = ["list", b[1], plain(last[1])]
        else:
            out.append(list(b))
    return out


class Doc(Deck):
    def section(self, eyebrow, title, blocks):
        self.head, self.y, self.count = (eyebrow, title), BOTTOM + 1, 0
        for i, b in enumerate(blocks):
            self.keep = 1.6 if i + 1 < len(blocks) and str(b[1]).endswith(":") else 0  # a caption stays with its table
            getattr(self, f"add_{b[0]}")(b)

    def page(self):
        eyebrow, title = self.head
        self.slide(eyebrow, title + (" (continued)" if self.count else ""), accent=TEAL if self.n % 2 else ROSE)
        self.count, self.y = self.count + 1, TOP

    def add_text(self, b):
        h = lines_for(b[1], W) * LINE
        if self.y + h + self.keep > BOTTOM:
            self.page()
        self.text(L, self.y, W, h, [runs(b[1])], SIZE + .5, SLATE)
        self.y += h + GAP

    def add_list(self, b):
        label, items = b[2] if len(b) > 2 else "", b[1]
        top = .62 if label else .28
        while items:
            if self.y + top + .6 > BOTTOM:
                self.page()
            take, h = 0, top + .15
            for item in items:
                more = lines_for(item, W - .9) * LINE + .1
                if take and self.y + h + more > BOTTOM:
                    break
                h, take = h + more, take + 1
            self.box(L, self.y, W, h)
            if label:
                self.text(L + .3, self.y + .24, W - .6, .2, label.upper(), 10.5, TEAL, True, "JetBrains Mono")
            self.bullets([runs(i) for i in items[:take]], L + .3, self.y + top, W - .6, h - top, SIZE + .5, 6)
            self.y, items = self.y + h + GAP, items[take:]

    def add_form(self, b):
        """Fields the member fills in: an empty cell next to each question."""
        n = len(b[1])
        h = .72 if n > 2 else .4
        if self.y + h * n + .36 > BOTTOM:
            self.page()
        self.table(["Item", "Your answer"], [[f, ""] for f in b[1]], [1.2, 3], y=self.y, row_h=h, size=SIZE)
        self.s.shapes[-1].table.rows[0].height = int(.36 * 914400)
        self.y += h * n + .36 + GAP

    def add_table(self, b):
        head, rows = b[1], [[plain(c) for c in r] for r in b[2]]
        size = SIZE if len(head) < 6 else 11.5
        cols = [[r[j] for r in [head, *rows]] for j in range(len(head))]
        # Column width follows the amount of text, but the longest word always fits.
        need = [min(max(max(len(w) for c in col for w in (c.split() or [""])) * 1.25, max(map(len, col)) ** .75 * 1.6, 7), 95) for col in cols]
        widths = [W * v / sum(need) for v in need]
        char = CHAR * size / SIZE
        height = lambda r: max(max(1, math.ceil(len(c) * char / (w - .2))) for c, w in zip(r, widths)) * LINE * size / SIZE + .17
        while rows:
            if self.y + height(head) + height(rows[0]) > BOTTOM:
                self.page()
            h, take = height(head), 0
            for r in rows:
                if take and self.y + h + height(r) > BOTTOM:
                    break
                h, take = h + height(r), take + 1
            if take < min(3, len(rows)) and self.y > TOP:
                self.page()  # do not leave a stub of a table at the bottom
                continue
            self.table(head, rows[:take], need, y=self.y, row_h=.4, size=size)
            t = self.s.shapes[-1].table
            for i, r in enumerate([head, *rows[:take]]):
                t.rows[i].height = int(height(r) * 914400)
            self.y, rows = self.y + h + GAP, rows[take:]


def build(source, target, eyebrow, title, subtitle, template):
    d = Doc(io.BytesIO(template))
    d.dark(f"Yarmouk University · DA 360 · {eyebrow}", title, subtitle)
    pages, personal, intro = [], [], []
    for level, name, blocks in parse(deck_names((DOCS / source).read_text(encoding="utf-8"))):
        name = re.sub(r"^\d+\. | \(each member.*\)", "", name)
        blocks = group([b for b in blocks if "Copy this block" not in str(b[1])])
        for b in blocks:
            if b[0] == "table" and not any(map(any, b[2])):  # an empty form: number the lines to fill in
                b[2] = [[f"Colleague {k + 1}", *row[1:]] for k, row in enumerate(b[2])]
        if level == 1:
            intro = blocks  # shown at the top of the first page
        elif blocks:
            (personal if any(b[0] == "form" for b in blocks) else pages).append((name, blocks))
    for i, (name, blocks) in enumerate(merge_short(pages)):
        d.section(title, name, blocks if i else intro + blocks)
    for i in range(MEMBERS):
        for name, blocks in personal:
            d.section(f"{title} · member {i + 1}", name, blocks if pages else intro + blocks)
    d.save(OUT / target)


if __name__ == "__main__":
    template = Path(sys.argv[1] if len(sys.argv) > 1 else OUT / "M3_Documentation.pptx").read_bytes()
    for f in FILES:
        build(*f, template)
