"""
Builds The AI Concept Atlas PDF from the plain-text content files.

Content format, one entry per block:
  ## Part title
  > Part introduction
  ### Subsection
  @ Name | When, who | M3 M5   (use - for no module)
  P: plain-language line
  T: technical line
  L: lineage line
"""

import glob
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
import json
from PIL import Image as PILImage

FIGS = json.load(open(HERE / "figs" / "manifest.json"))
for _f in FIGS.values():
    _f["file"] = str(HERE / "figs" / _f["file"])


def load_examples():
    """Parse examples/*.txt into {concept name: example text}, rejecting duplicates."""
    ex, name = {}, None
    for path in sorted(glob.glob(str(HERE / "examples" / "*.txt"))):
        for raw in open(path, encoding="utf-8"):
            line = raw.strip()
            if line.startswith("@ "):
                name = line[2:].strip()
                if name in ex:
                    raise SystemExit(f"Duplicate example for: {name}")
                ex[name] = None
            elif line.startswith("E: "):
                ex[name] = line[3:].strip()
            elif line:
                raise SystemExit(f"{path}: unrecognized line: {line}")
    return ex


EXAMPLES = load_examples()
from reportlab.platypus.tableofcontents import TableOfContents

import matplotlib
FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")  # bundled with matplotlib, works everywhere
pdfmetrics.registerFont(TTFont("DV", f"{FONT_DIR}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", f"{FONT_DIR}/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", f"{FONT_DIR}/DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", f"{FONT_DIR}/DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK = colors.HexColor("#14213D")
MUTED = colors.HexColor("#5C677D")
ACCENT = colors.HexColor("#1D6F8F")
PLAIN_C = colors.HexColor("#2A7A3B")
TECH_C = colors.HexColor("#8A3B12")
RULE = colors.HexColor("#D9DEE6")
SOFT = colors.HexColor("#F3F6FA")

MODULES = {
    "M0": "Infrastructure and setup",
    "M1": "Train a model from scratch (nanochat)",
    "M2": "Look inside a model (TransformerLens)",
    "M3": "Fine-tune for medicine (LoRA and DoRA on MedMCQA)",
    "M4": "Reinforcement learning (GRPO with verifiable rewards)",
    "M5": "What fine-tuning changed inside (SAEs, circuit tracer)",
    "M6": "Beyond text (vision, audio, video)",
    "M7": "The agentic layer (Claude and OpenAI patterns)",
    "M8": "Evaluation harness",
}
MODULE_COLORS = {
    "M0": "#6B7280", "M1": "#1D4ED8", "M2": "#0E7490", "M3": "#15803D",
    "M4": "#B45309", "M5": "#7C3AED", "M6": "#BE185D", "M7": "#0F766E", "M8": "#B91C1C",
}

S = {
    "cover_title": ParagraphStyle("ct", fontName="DV-B", fontSize=34, leading=40, textColor=INK, alignment=TA_CENTER),
    "cover_sub": ParagraphStyle("cs", fontName="DV", fontSize=13, leading=19, textColor=MUTED, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=19, leading=24, textColor=INK, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=6),
    "intro": ParagraphStyle("intro", fontName="DV-I", fontSize=10, leading=14.5, textColor=MUTED, spaceAfter=10),
    "name": ParagraphStyle("name", fontName="DV-B", fontSize=10.5, leading=13.5, textColor=INK),
    "meta": ParagraphStyle("meta", fontName="DV", fontSize=8, leading=11, textColor=MUTED),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.2, leading=12.8, textColor=INK, leftIndent=0),
    "lineage": ParagraphStyle("lin", fontName="DV-I", fontSize=8.4, leading=11.5, textColor=MUTED),
    "text": ParagraphStyle("text", fontName="DV", fontSize=10, leading=14.5, textColor=INK, spaceAfter=7),
    "small": ParagraphStyle("small", fontName="DV", fontSize=9, leading=12.5, textColor=INK),
    "h1x": ParagraphStyle("h1x", fontName="DV-B", fontSize=19, leading=24, textColor=INK, spaceAfter=6),
    "h2x": ParagraphStyle("h2x", fontName="DV-B", fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=6),
    "toc0": ParagraphStyle("toc0", fontName="DV-B", fontSize=10.5, leading=16, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName="DV", fontSize=9, leading=13, leftIndent=14, textColor=MUTED),
}


def parse(path):
    """Parse one content file into a list of ('part'|'intro'|'sub'|'entry', data)."""
    items, entry = [], None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n").strip()
        if not line:
            continue
        if line.startswith("## "):
            items.append(("part", line[3:].strip()))
        elif line.startswith("### "):
            items.append(("sub", line[4:].strip()))
        elif line.startswith("> "):
            items.append(("intro", line[2:].strip()))
        elif line.startswith("@ "):
            parts = [p.strip() for p in line[2:].split("|")]
            if len(parts) != 3:
                raise ValueError(f"{path}: bad header: {line}")
            name, when, mods = parts
            entry = {"name": name, "when": when,
                     "mods": [] if mods == "-" else mods.split(),
                     "P": None, "T": None, "L": None, "file": os.path.basename(path)}
            items.append(("entry", entry))
        elif line[:3] in ("P: ", "T: ", "L: "):
            entry[line[0]] = line[3:].strip()
        else:
            raise ValueError(f"{path}: unrecognized line: {line}")
    return items


def validate(all_items):
    problems, names = [], set()
    for kind, data in all_items:
        if kind != "entry":
            continue
        for field in ("P", "T", "L"):
            if not data[field]:
                problems.append(f"{data['name']}: missing {field}")
        for m in data["mods"]:
            if m not in MODULES:
                problems.append(f"{data['name']}: unknown module {m}")
        if data["name"] in names:
            problems.append(f"duplicate entry name: {data['name']}")
        names.add(data["name"])
        for field in ("name", "when", "P", "T", "L"):
            text = data[field] or ""
            stripped = re.sub(r"</?(sub|super|i|b)>", "", text)
            if "&" in stripped or "<" in stripped or ">" in stripped:
                problems.append(f"{data['name']}: unescaped markup character in {field}")
            try:
                Paragraph(text, S["body"])
            except Exception as exc:  # reportlab markup parse failures
                problems.append(f"{data['name']}: markup error in {field}: {exc}")
    return problems


def pill(mod):
    return f'<font color="{MODULE_COLORS[mod]}"><b>{mod}</b></font>'


def entry_flowables(e):
    tag = "  ".join(pill(m) for m in e["mods"]) if e["mods"] else '<font color="#9AA3B2">reference</font>'
    rows = [
        Paragraph(e["name"], S["name"]),
        Paragraph(f'{e["when"]}  ·  {tag}', S["meta"]),
        Spacer(1, 2.5),
        Paragraph(f'<font color="#2A7A3B"><b>Plain</b></font>  {e["P"]}', S["body"]),
        Spacer(1, 1.8),
        Paragraph(f'<font color="#8A3B12"><b>Technical</b></font>  {e["T"]}', S["body"]),
        Spacer(1, 1.8),
        Paragraph(f'<font color="#6D28D9"><b>Example</b></font>  {EXAMPLES[e["name"]]}', S["body"]),
        Spacer(1, 1.8),
        Paragraph(f'Lineage: {e["L"]}', S["lineage"]),
    ]
    if e["name"] in FIGS:
        f = FIGS[e["name"]]
        w_px, h_px = PILImage.open(f["file"]).size
        width = 150 * mm
        rows += [Spacer(1, 4), Image(f["file"], width=width, height=width * h_px / w_px),
                 Paragraph(f'<font color="#1D6F8F"><b>What to notice</b></font>  {f["caption"]}', S["lineage"])]
    box = Table([[rows]], colWidths=[170 * mm])
    box.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [KeepTogether([box])]


class AtlasDoc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(path, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                         topMargin=18 * mm, bottomMargin=18 * mm,
                         title="The AI Concept Atlas", author="Built for the ai_neuralwire learning program")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame]),
            PageTemplate(id="body", frames=[frame], onPage=self._decorate),
        ])

    def _decorate(self, canv, doc):
        canv.saveState()
        canv.setFont("DV", 7.5)
        canv.setFillColor(MUTED)
        canv.drawString(20 * mm, 10 * mm, "The AI Concept Atlas  ·  1943 to October 2026")
        canv.drawRightString(A4[0] - 20 * mm, 10 * mm, str(doc.page))
        canv.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style = flowable.style.name
            if style == "h1":
                self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))
            elif style == "h2":
                self.notify("TOCEntry", (1, flowable.getPlainText(), self.page))


def build():
    files = sorted(glob.glob(str(HERE / "content" / "*.txt")))
    items = []
    for f in files:
        items.extend(parse(f))

    problems = validate(items)
    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)

    entries = [d for k, d in items if k == "entry"]
    names = {e["name"] for e in entries}
    missing_ex = [n for n in names if not EXAMPLES.get(n)]
    orphan_ex = [n for n in EXAMPLES if n not in names]
    if missing_ex or orphan_ex:
        raise SystemExit(f"Examples missing for {missing_ex}; examples with no concept: {orphan_ex}")
    for n, t in EXAMPLES.items():
        stripped = re.sub(r"</?(sub|super|i|b)>", "", t)
        if "&" in stripped or "<" in stripped or ">" in stripped:
            raise SystemExit(f"Unescaped markup in example for {n}")
        Paragraph(t, S["body"])
    print(f"{len(EXAMPLES)} examples matched one-to-one with concepts")
    orphans = [n for n in FIGS if n not in names]
    if orphans:
        raise SystemExit(f"Diagrams with no matching entry: {orphans}")
    print(f"{len(FIGS)} diagrams matched to entries")
    print(f"Validated {len(entries)} entries across {sum(1 for k, _ in items if k == 'part')} parts")

    story = []
    # Cover
    story.append(Spacer(1, 60 * mm))
    story.append(Paragraph("The AI Concept Atlas", S["cover_title"]))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("Every major idea in artificial intelligence, in the order it happened,<br/>"
                           "from the first artificial neuron in 1943 to agentic AI in October 2026", S["cover_sub"]))
    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph(f"{len(entries)} concepts  ·  {len(FIGS)} diagrams  ·  each one explained plainly, technically and with a real example  ·  "
                           "each one linked to the module where you will build it", S["cover_sub"]))
    from reportlab.platypus.doctemplate import NextPageTemplate
    story.append(NextPageTemplate("body"))
    story.append(PageBreak())

    # How to read
    story.append(Paragraph("How to read this atlas", S["h1x"]))
    for t in [
        "Every concept gets four lines. <b>Plain</b> is written so that someone with no technical background understands what the thing does. <b>Technical</b> gives the real detail, including the formula where one exists. <b>Example</b> shows it applied to a real situation: use it here, and this is what changes. <b>Lineage</b> says what the idea grew out of and what it led to, so you can always trace where something came from.",
        "Parts 1 to 7 run in historical order, from the math foundations through October 2026. Parts 8 to 10 are references that run across the whole timeline: the hardware and data that made AI possible, how models are evaluated, and the models themselves with where to get them.",
        "The colored tag on each concept is the build module where you will meet it with your own hands. The math never arrives first. You run an experiment, see something change, and the concept tagged to that module is the explanation for what you just saw. Concepts tagged <i>reference</i> are worth knowing but do not have a dedicated experiment.",
        "Part 7 ages fastest. Anything about the 2025-2026 frontier, especially model rankings and product names, should be re-checked against current sources before you rely on it.",
    ]:
        story.append(Paragraph(t, S["text"]))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("The build modules", S["h2x"]))
    legend = [[Paragraph(pill(m), S["small"]), Paragraph(desc, S["small"])] for m, desc in MODULES.items()]
    lt = Table(legend, colWidths=[16 * mm, 150 * mm])
    lt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(lt)
    story.append(PageBreak())

    # Contents
    story.append(Paragraph("Contents", S["h1"].clone("toch")))
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"], S["toc1"]]
    story.append(toc)
    story.append(PageBreak())

    # Parts
    first_part = True
    for kind, data in items:
        if kind == "part":
            if not first_part:
                story.append(PageBreak())
            first_part = False
            story.append(Paragraph(data, S["h1"]))
        elif kind == "intro":
            story.append(Paragraph(data, S["intro"]))
        elif kind == "sub":
            story.append(Paragraph(data, S["h2"]))
        elif kind == "entry":
            story.extend(entry_flowables(data))

    # Lineage map
    story.append(PageBreak())
    story.append(Paragraph("The main thread: how it all connects", S["h1"]))
    story.append(Paragraph("If you remember one chain from this atlas, make it this one. Each step solved the problem the previous one left behind.", S["intro"]))
    chain = [
        ("1943", "Artificial neuron", "a model of a brain cell"),
        ("1958", "Perceptron", "the first machine that learns from mistakes"),
        ("1969", "XOR problem", "one layer is not enough, and nobody can train more"),
        ("1986", "Backpropagation", "now multilayer networks can be trained"),
        ("1997", "LSTM", "networks can remember across long sequences"),
        ("2012", "AlexNet", "GPUs plus big data make deep networks win"),
        ("2014", "Attention", "stop squeezing a sentence into one vector"),
        ("2017", "Transformer", "attention everywhere, fully parallel"),
        ("2018-20", "GPT and scaling laws", "bigger models improve predictably"),
        ("2022", "RLHF and ChatGPT", "models learn to be helpful from preferences"),
        ("2023", "Open weights and LoRA", "anyone can fine-tune on one GPU"),
        ("2023-24", "SAEs and steering", "we can finally see features inside"),
        ("2024", "Test-time compute", "thinking longer beats being bigger"),
        ("2025", "GRPO and R1", "reasoning learned from checkable rewards"),
        ("2025-26", "Agents and harnesses", "a model plus a harness that makes it reliable"),
    ]
    rows = [[Paragraph(f"<b>{y}</b>", S["small"]), Paragraph(f"<b>{n}</b>", S["small"]), Paragraph(w, S["small"])]
            for y, n, w in chain]
    ct = Table(rows, colWidths=[22 * mm, 52 * mm, 96 * mm])
    ct.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [SOFT, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ct)

    # Module index
    story.append(PageBreak())
    story.append(Paragraph("Index: concepts by build module", S["h1"]))
    story.append(Paragraph("Use this when you start a module: these are the concepts that module's experiments will make concrete.", S["intro"]))
    for m, desc in MODULES.items():
        names = [e["name"] for e in entries if m in e["mods"]]
        story.append(Paragraph(f'{pill(m)}  <b>{desc}</b>  <font color="#5C677D">({len(names)} concepts)</font>', S["h2x"]))
        story.append(Paragraph("  ·  ".join(names) if names else "None yet.", S["small"]))

    out = str(HERE / "AI_Concept_Atlas.pdf")
    doc = AtlasDoc(out)
    doc.multiBuild(story)
    print("Built", out)


if __name__ == "__main__":
    build()
