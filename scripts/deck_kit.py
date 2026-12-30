"""Slide building blocks that copy the Milestone 2 deck: same file, cover, fonts, colours and grid."""
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

INK, SLATE, MUTED, PALE = "0F172A", "334155", "475569", "CBD5E1"
PANEL, WHITE, ROSE, TEAL, BLUSH = "F8FAFC", "FFFFFF", "E11D48", "0D9488", "FFF1F2"
HEAD, BODY, MONO = "Space Grotesk", "Inter", "JetBrains Mono"
L, W = 0.67, 12.0  # left margin and content width used in M2


class Deck:
    def __init__(self, template):
        self.p = Presentation(template)
        ids = self.p.slides._sldIdLst
        for s in list(ids)[1:]:  # keep the university cover with names and supervisor
            self.p.part.drop_rel(s.get(qn("r:id")))
            ids.remove(s)
        self.layout = next(x for x in self.p.slide_layouts if x.name == "Title Only")
        self.n = 0

    def _new(self, bg):
        s = self.p.slides.add_slide(self.layout)
        for ph in list(s.placeholders):
            if ph.placeholder_format.type != 1 and ph.placeholder_format.idx != 0:
                ph._element.getparent().remove(ph._element)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = RGBColor.from_string(bg)
        self.s, self.bg = s, bg
        return s

    def _fill(self, tf, paras, size, color, bold, font, align, gap=0):
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(gap)
            for part in (para if isinstance(para, tuple) else (para,)):
                t, b = (part[2:], True) if part.startswith("**") else (part, bold)
                r = p.add_run()
                r.text = t
                r.font.size, r.font.bold, r.font.name = Pt(size), b, font
                r.font.color.rgb = RGBColor.from_string(color)

    def text(self, x, y, w, h, paras, size=13.5, color=SLATE, bold=False, font=BODY, align=PP_ALIGN.LEFT, gap=0, anchor=MSO_ANCHOR.TOP):
        b = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        self._fill(b.text_frame, paras, size, color, bold, font, align, gap)
        b.text_frame.vertical_anchor = anchor
        return b

    def box(self, x, y, w, h, fill=None, radius=0.125):
        fill = fill or (WHITE if self.bg == PANEL else PANEL)
        b = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        b.adjustments[0] = radius / min(w, h)
        b.fill.solid()
        b.fill.fore_color.rgb = RGBColor.from_string(fill)
        b.line.fill.background()
        b.shadow.inherit = False
        return b

    def slide(self, eyebrow, title, notes="", accent=ROSE):
        self.n += 1
        self._new(WHITE if self.n % 2 else PANEL)
        t = self.s.shapes.title
        t.left, t.top, t.width, t.height = (Inches(v) for v in (L, 0.77, W, 0.45))
        self._fill(t.text_frame, title, 24, INK, True, HEAD, PP_ALIGN.LEFT)
        t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        self.text(L, 0.5, W, 0.2, eyebrow.upper(), 10.5, accent, True, MONO)
        self.text(12.17, 7.05, 0.5, 0.2, str(len(self.p.slides)), 10.5, MUTED, font=MONO, align=PP_ALIGN.RIGHT)
        if notes:
            self.s.notes_slide.notes_text_frame.text = notes
        return self.s

    def dark(self, eyebrow, title, sub, centered=False, notes=""):
        s = self._new(INK)
        t, c = s.shapes.title, PP_ALIGN.CENTER if centered else PP_ALIGN.LEFT
        t.left, t.top, t.width, t.height = (Inches(v) for v in ((1.06, 2.75, 11.21, 1.25) if centered else (L, 2.83, 9.8, 1.3)))
        self._fill(t.text_frame, title, 34.5 if centered else 39, PANEL, True, HEAD, c)
        t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        self.text(1.85 if centered else L, 4.21, 9.64 if centered else 10.2, 0.7, sub, 15, PALE, align=c)
        self.text(1.06 if centered else L, 2.4 if centered else 0.54, 11.21 if centered else 9, 0.2, eyebrow.upper(), 10.5, ROSE, True, MONO, c)
        r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, *(Inches(v) for v in ((6.38, 5.1, 0.58, 0.04) if centered else (12.17, 0.62, 0.5, 0.04))))
        r.fill.solid(); r.fill.fore_color.rgb = RGBColor.from_string(ROSE); r.line.fill.background(); r.shadow.inherit = False
        if notes:
            s.notes_slide.notes_text_frame.text = notes

    def cards(self, items, y=2.0, h=1.9, cols=None, gap=0.3, x=L, w=W):
        """items: (label, heading, text)."""
        cols = cols or len(items)
        cw = (w - gap * (cols - 1)) / cols
        for i, (label, head, body) in enumerate(items):
            cx, cy = x + (i % cols) * (cw + gap), y + (i // cols) * (h + gap)
            self.box(cx, cy, cw, h)
            top = cy + 0.24
            if label:
                self.text(cx + 0.25, top, cw - 0.5, 0.2, label.upper(), 10.5, ROSE if i % 2 == 0 else TEAL, True, MONO)
                top += 0.29
            self.text(cx + 0.25, top, cw - 0.45, 0.32, head, 16.5, INK, True, HEAD)
            self.text(cx + 0.25, top + 0.42, cw - 0.45, h - (top + 0.42 - cy) - 0.12, body, 13.5, MUTED)

    def stats(self, items, y=1.75, h=1.55, gap=0.33, x=L, w=W):
        cw = (w - gap * (len(items) - 1)) / len(items)
        for i, (v, label) in enumerate(items):
            cx = x + i * (cw + gap)
            self.box(cx, y, cw, h)
            self.text(cx + 0.27, y + 0.2, cw - 0.4, 0.6, v, 36, (ROSE, TEAL, INK, INK)[i % 4], True)
            self.text(cx + 0.27, y + 0.88, cw - 0.45, h - 0.95, label, 13.5, SLATE)

    def table(self, head, rows, widths, y=1.85, row_h=0.46, x=L, w=W, size=13.5, strong=(), mark=(), center_from=99):
        t = self.s.shapes.add_table(len(rows) + 1, len(head), Inches(x), Inches(y), Inches(w), Inches(row_h * (len(rows) + 1)))
        pr = t._element.graphic.graphicData.tbl.tblPr
        for a in list(pr.attrib):
            if a != "firstRow":
                del pr.attrib[a]
        for ch in list(pr):
            pr.remove(ch)
        t = t.table
        for c, v in zip(t.columns, widths):
            c.width = Inches(w * v / sum(widths))
        for i, row in enumerate([head, *rows]):
            t.rows[i].height = Inches(row_h)
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.fill.solid()
                hot = i - 1 in mark
                c.fill.fore_color.rgb = RGBColor.from_string(INK if i == 0 else BLUSH if hot else (WHITE if self.bg == PANEL else PANEL))
                self._fill(c.text_frame, str(v), size, PANEL if i == 0 else ROSE if hot and j == 0 else TEAL if j in strong else INK if j == 0 else SLATE,
                           i == 0 or j == 0 or j in strong, BODY, PP_ALIGN.CENTER if j >= center_from else PP_ALIGN.LEFT)
                c.margin_left = c.margin_right = Inches(0.08)
                c.margin_top = c.margin_bottom = Inches(0.03)
                pr = c._tc.get_or_add_tcPr()  # no grid lines, as in M2
                for k, side in enumerate(("lnL", "lnR", "lnT", "lnB")):
                    ln = pr.makeelement(qn(f"a:{side}"), {})
                    ln.append(ln.makeelement(qn("a:noFill"), {}))
                    pr.insert(k, ln)

    def picture(self, path, x, y, w, h, alt="", panel=False):
        """Fit an image inside a box, centred, keeping its proportions."""
        iw, ih = Image.open(path).size
        if panel:
            self.box(x, y, w, h, WHITE)
            x, y, w, h = x + 0.12, y + 0.12, w - 0.24, h - 0.24
        k = min(w / iw, h / ih)
        pic = self.s.shapes.add_picture(str(path), Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k), Inches(ih * k))
        pic._element.nvPicPr.cNvPr.set("descr", alt)

    def bullets(self, items, x=L, y=1.85, w=W, h=4.5, size=14, gap=9):
        b = self.text(x, y, w, h, items, size, SLATE, gap=gap)
        for p in b.text_frame.paragraphs:
            pr = p._p.get_or_add_pPr()
            pr.set("marL", "228600"); pr.set("indent", "-228600")
            bu = pr.makeelement(qn("a:buChar"), {"char": "•"})
            pr.append(bu)

    def panel(self, label, items, x, y, w, h, accent=ROSE, size=13.5):
        self.box(x, y, w, h)
        self.text(x + 0.3, y + 0.26, w - 0.6, 0.2, label.upper(), 10.5, accent, True, MONO)
        self.bullets(items, x + 0.3, y + 0.62, w - 0.6, h - 0.8, size, 7)

    def save(self, path):
        self.p.save(path)
        print("wrote", path.name, len(self.p.slides), "slides")
