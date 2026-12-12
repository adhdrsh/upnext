"""Build the one-page project abstract, reports/upnext_abstract.pdf.

The numbers are copied from the README tables, which are copied from reports/*.json.
When results change, edit the text here and rebuild:

    .venv/bin/pip install -e ".[docs]"
    .venv/bin/python scripts/make_abstract.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "reports" / "upnext_abstract.pdf"
INK = colors.Color(0.102, 0.102, 0.102)
GREY = colors.Color(0.333, 0.333, 0.333)

title = ParagraphStyle("title", fontName="Times-Bold", fontSize=17, leading=21, alignment=TA_CENTER, textColor=INK)
subtitle = ParagraphStyle("subtitle", fontName="Times-Roman", fontSize=13, leading=17, alignment=TA_CENTER, textColor=INK)
meta = ParagraphStyle("meta", fontName="Times-Italic", fontSize=10.5, leading=14, alignment=TA_CENTER, textColor=GREY)
heading = ParagraphStyle("heading", fontName="Times-Bold", fontSize=11.5, leading=14, textColor=INK,
                         spaceBefore=8, spaceAfter=4)
body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.6, leading=14.4, alignment=TA_JUSTIFY,
                      textColor=INK, spaceAfter=5)
cell = ParagraphStyle("cell", fontName="Times-Roman", fontSize=10, leading=12.5, textColor=INK)
cell_head = ParagraphStyle("cell_head", parent=cell, fontName="Times-Bold")
note = ParagraphStyle("note", fontName="Times-Roman", fontSize=9.6, leading=12.5, textColor=INK, spaceBefore=4)

ABSTRACT = [
    "Next-item recommendation predicts what a person will play next from their recent activity. Published "
    "evaluations have repeatedly found that neural sequence models fail to beat simple counting and "
    "neighbourhood methods once both are scored fairly. This project tests that claim on ListenBrainz, an "
    "openly licensed (CC0) music listening log. From 285 million plays "
    "by 51,330 users, it takes 15 days (22 November to 6 December 2026; 24.9 million plays), keeps the 100,000 "
    "most-played recordings and cuts each user's stream into sessions at 30-minute gaps. Sessions starting "
    "before 4 December train the models; the last three days are held out for testing. Models are scored by "
    "hit rate and mean reciprocal rank (MRR) at 20, with paired bootstrap intervals by session.",

    "A first-order Markov model, which looks only at the previous song, reaches a hit rate of 0.337. A tuned GRU "
    "stays below it (paired difference -0.030, interval -0.032 to -0.027). A SASRec-style transformer passes "
    "Markov on hit rate by a small margin that held in each of three training seeds (+0.005 to +0.008, every "
    "paired interval above zero), but ranks the right song lower in every seed. Blending Markov with the "
    "transformer gives the best hit rate, 0.361 in every seed. The transformer scores 0.055 to 0.058 on the 54% "
    "of transitions never seen in training, where Markov scores zero, and its lead grows with how much of the "
    "session it has seen. Scored once more on 111,571 test sessions no earlier decision had seen, all fifteen "
    "predictions fixed in advance held. Standing in an artist's top song for a song outside the catalogue "
    "lowered every system (blend -0.012). Opened to all 2.1 million songs heard in training, Markov blended "
    "with a transformer over the 425,461 played five times or more scores 0.307 against Markov's 0.287 "
    "(+0.021), as predicted. "
    "The published finding holds for the GRU but, narrowly, not for the transformer.",
]

ROWS = [
    ("Model", "Hit rate at 20", "95% interval", "MRR at 20"),
    ("Popularity", "0.019", "0.018 to 0.021", "0.006"),
    ("Session co-occurrence", "0.297", "0.292 to 0.302", "0.131"),
    ("Markov (previous song only)", "0.337", "0.331 to 0.342", "0.229"),
    ("GRU, tuned", "0.307", "0.302 to 0.312", "0.212"),
    ("Transformer, 3 seeds", "0.342 to 0.345", "0.336 to 0.350", "0.216 to 0.217"),
    ("Markov + GRU blend", "0.351", "0.346 to 0.356", "0.236"),
    ("Markov + transformer blend, 3 seeds", "0.361", "0.355 to 0.366", "0.226 to 0.231"),
]
TABLE_NOTE = ("Same 20,000 test sessions (4 to 6 December 2026) for every model. Three-seed rows give the lowest "
              "to highest seed; their interval spans the lowest lower and highest upper bound.")

LIMITATIONS = (
    "Requiring a matched recording identifier and capping the catalogue keeps about 28% of plays, so the scores "
    "describe popular, well-catalogued music. The test period is three days, and repeat plays make up 19% of "
    "test targets. Three seeds (a spread of about 0.003) are too few for an interval on seed variation. "
    "The blend's MRR against Markov changes sign with its tuned weight. A local demo serves the open blend for "
    "any song heard in training; nothing was tested with listeners."
)
KEYWORDS = ("session-based recommendation, next-item prediction, music recommendation, GRU4Rec, SASRec, "
            "Markov models, offline evaluation, ListenBrainz")


def build(out: Path = OUT) -> int:
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=76.87, rightMargin=76.87, topMargin=56, bottomMargin=48,
                            title="upnext: project abstract",
                            subject="Next-song recommendation on ListenBrainz listening logs")
    width = A4[0] - 2 * 76.87
    table = Table([[Paragraph(c, cell_head if i == 0 else cell) for c in r] for i, r in enumerate(ROWS)],
                  colWidths=[width * 0.40, width * 0.19, width * 0.22, width * 0.19])
    table.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story = [
        Paragraph("Do Sequence Models Beat Simple Baselines at Predicting the Next Song?", title), Spacer(1, 3),
        Paragraph("An evaluation on ListenBrainz listening logs", subtitle), Spacer(1, 2),
        Paragraph("Project abstract · work in progress · December 2026", meta), Spacer(1, 3),
        HRFlowable(width="100%", thickness=0.6, color=colors.Color(0.6, 0.6, 0.6)),
        Paragraph("Abstract", heading), *[Paragraph(p, body) for p in ABSTRACT],
        Paragraph("Results to date", heading), table, Paragraph(TABLE_NOTE, note),
        Paragraph("Limitations", heading), Paragraph(LIMITATIONS, body),
        Paragraph(f"<b>Keywords:</b> {KEYWORDS}", note),
    ]
    pages = []
    doc.build(story, onLaterPages=lambda c, d: pages.append(d.page))
    return 1 + len(pages)


if __name__ == "__main__":
    n = build()
    print(f"saved {OUT} ({n} page{'s' if n > 1 else ''})")
    sys.exit(0 if n == 1 else "the abstract no longer fits on one page; shorten the text")
