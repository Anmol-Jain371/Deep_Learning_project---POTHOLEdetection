# RoadVision AI — revised research paper

**Authors:** Akash Bhagoji and Anmol Jain  
**Affiliation for both:** Department of MCA, R V College of Engineering, Bengaluru, Karnataka, India.

## Read the documents

- `RoadVision_Research_Paper_Revised.pdf`: the main paper, arranged as Introduction, Related Work, Proposed Work, Results and Discussion, Conclusion, and Future Work, followed by references.
- `RoadVision_Supplementary_Material.pdf`: complete mathematical detail, five algorithm listings, implementation and API workflow, experimental design, secondary measurements, source audit, effective parameters, and artifact traceability.
- `main.tex` and `supplement.tex`: the editable, self-contained LaTeX masters. Edit these directly; no other project checkout is needed to compile them.

The supplied `SEA_MINE_Detection.pdf` was used only as a presentation reference for the section sequence, two-column organization, diagrams, and comparison tables. Its text, results, and citations were not imported. The main paper uses IEEEtran conference formatting. A target venue was not supplied, so venue-specific compliance has not been established. Emails are omitted because none were provided.

The original 19-page comprehensive draft remains preserved in the sibling `complete_ieee` directory in the project. `PRIOR_DRAFT_IDENTITY.json` records its SHA-256 identities before this revision. It is not required to build this package.

## Build

Install a TeX distribution providing `pdflatex`, `bibtex`, `IEEEtran`, `cite`, `amsmath`, `amssymb`, `amsfonts`, `algorithm`, `algorithmic`, `graphicx`, `booktabs`, `array`, `microtype`, `url`, and `hyperref`.

With these tools on `PATH`, run from PowerShell:

```powershell
.\build.ps1
```

Alternatively, supply the installed TeX binary directory:

```powershell
.\build.ps1 -TexBin 'C:\path\to\tex\bin'
```

Manual cross-platform equivalent:

```sh
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Research_Paper_Revised main.tex
bibtex RoadVision_Research_Paper_Revised
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Research_Paper_Revised main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Research_Paper_Revised main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Supplementary_Material supplement.tex
bibtex RoadVision_Supplementary_Material
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Supplementary_Material supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=RoadVision_Supplementary_Material supplement.tex
```

Prebuilt figures are included, so Python is unnecessary for compilation. Optional regeneration uses Python with Matplotlib, NumPy, and Pillow:

```sh
python figures/generate_complete_figures.py
python figures/generate_revised_figures.py
```

These scripts use saved observations and result files; they do not train models or run inference. `figures/fig2_annulus_core.tex` is the standalone LaTeX source for the included annular-region diagram. Its prebuilt PDF can be used directly.

## Evidence and interpretation

Canonical benchmark: `phase13b_full_20261127_141045_379088`, dated 27 November 2026. Earlier timing runs are not pooled. `data/` contains saved result snapshots, effective configuration, environment/checkpoint identities, tables, and the archived inspection illustration with provenance. `CANONICAL_RESULT_INDEX.csv` maps scalar result paths. Full datasets, videos, and model weights are not redistributed.

The study reports exploratory detector performance, synthetic relative-geometry tests, a single frozen scheduler replay, and constructed downstream controls. Relative inverse-depth scores are not calibrated centimetres, area, or volume. Simulated replay FPS is not measured live application throughput. Fresh coverage and availability including cached values are reported separately. The illustration uses an archived source frame; its visual content and visible source marks are retained, and it is not independent ground truth.

`SOFTWARE_REVIEW.md` and `verify_software_findings.py` document the separate 2 December source review, including 197 passing tests and one additional discovery-error module. The optional reproduction script requires the full project and its existing dependencies:

```sh
python verify_software_findings.py --repo-root /path/to/Deep_Learning_project---POTHOLEdetection
```

No application code was repaired, no detector was retrained, and no scientific benchmark was rerun for this document revision. Known identity/export, CPU precision, feedback, evaluation-path, and maintenance-contract discrepancies are disclosed in both the paper and supplement.

## Verification records

`DOCUMENT_VALIDATION.json` records source/citation checks, clean LaTeX diagnostics, equation/figure/table counts, canonical snapshot hashes, headline arithmetic, rendered PDF identities, and preserved-draft checks. `PACKAGE_MANIFEST.json` lists the SHA-256 and size of every packaged payload file; the manifest does not hash itself. The archive is checked for CRC errors and for agreement with every payload hash.
