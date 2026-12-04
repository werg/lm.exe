# OpenType metric specialization

Each task binds a real font's named variation coordinates while leaving the glyph sequence dynamic. The source workspace contains the font's HVAR region program, horizontal metrics, evaluation kernel and family-specific OFL notice. The target is an executable shared pseudocode module. HarfBuzz supplies the oracle for every glyph. A separate process receives only the closed residual and the glyph-domain size. Real multilingual samples from googlefonts/lang also exercise ordering and repeated glyphs.

Across 785 acquired OFL variable fonts, 719 had qualifying instances. There were 4,680 accepted instances and 5,575,349 glyph comparisons. Deduplicating complete native functions leaves 4,588 tasks across 536 font families. The repository-level origin is google/fonts; the split holds out font families within that repository. The shorter residuals also supply neural Apply examples. The workload covers horizontal advances in font units; shaping, kerning, vertical metrics and rasterization require separate data.

The source kernel and shared IR evaluator were both warmed on the same host. Each case records eight alternating paired timings on the same text vectors. Break-even uses construction time divided by the median time saved per application when positive. Construction measures width evaluation and IR compilation after HVAR extraction. Only 146 of 4,588 residuals had positive median savings and 529 were smaller than the serialized table plus JS kernel. Treat these examples as correctness supervision; speed and size rewards depend on what the candidate actually achieves. [Native and course receipts](observed.json) · [Per-case measurements](costs.json.gz)

From the repository root, clone googlefonts/lang at the language-sample revision in the receipt into `runs/collection-deps/fontlang`. Install fontTools 4.61.1 and uharfbuzz 0.52.0 in a Python environment. Node, Acorn and Bubblewrap are also required. Then run:

```bash
python tools/operational_semantics/font_metrics/collect.py
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/font_metrics/export.py
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/font_metrics/replay.py
python tools/operational_semantics/font_metrics/summarize.py
```

With a restored course bundle, `reference.py ROWS.jsonl ROW_ID TARGET.json` reconstructs a residual directly from the training row and source archive and checks its SHA-256. The raw font acquisition cache is unnecessary for that operation.
