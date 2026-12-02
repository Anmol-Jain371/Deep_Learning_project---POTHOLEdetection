# RoadVision AI - complete research manuscript

**Authors:** Akash Bhagoji and Anmol Jain  
**Title:** RoadVision AI: Budget-Aware Monocular Pothole Assessment Using Robust Surface Estimation and Validity-Aware Temporal Inference

This is a comprehensive IEEE-style research draft, with the complete perception method, mathematical formulation, five algorithms, application architecture, inspection workflow, controlled results, implementation audit, limitations, future work, and reproducibility appendices. Author affiliations and a target venue were not supplied; no affiliations, acceptance, funding, or venue compliance are invented.

## Main files

- `RoadVision_Research_Paper.pdf`: compiled paper.
- `RoadVision_Research_Paper.tex`: editable main source, including the core method and results.
- `sections/`: implementation, additional algorithms, experimental design, source audit, and appendices.
- `references.bib`: updated supplied bibliography; BibTeX prints the 31 entries actually cited.
- `figures/`: nine PDF figures, diagram/plot sources, and the saved-result plotting script.
- `data/`: frozen canonical result snapshots and the explicitly separate archived illustration.
- `SOFTWARE_REVIEW.md`: engineering findings and verification scope.
- `verify_software_findings.py`: optional lightweight reproductions against the full project checkout.
- `DOCUMENT_VALIDATION.json`: final build, citation, provenance, and layout checks.
- `PACKAGE_MANIFEST.json`: SHA-256 and byte counts for source-package contents.

## Build

Use a TeX distribution providing IEEEtran, algorithm, algorithmic, microtype, and the standard mathematical/graphics packages. From this directory:

```powershell
.\build.ps1
```

If the TeX executables are not on PATH:

```powershell
.\build.ps1 -TexBin 'C:\path\to\tex\bin\windows'
```

Equivalent commands for other platforms:

```sh
pdflatex -interaction=nonstopmode -halt-on-error RoadVision_Research_Paper.tex
bibtex RoadVision_Research_Paper
pdflatex -interaction=nonstopmode -halt-on-error RoadVision_Research_Paper.tex
pdflatex -interaction=nonstopmode -halt-on-error RoadVision_Research_Paper.tex
```

The paper can be compiled without model weights or raw datasets. Edit the final `.tex`, included sections, and `.bib` directly. The authoring helper `assemble_manuscript.py` in the project checkout is not required and is intentionally omitted from the portable source archive because it refers to the earlier local manuscript.

## Regenerate figures

The existing PDF figures are sufficient for compilation. With Python, NumPy, Matplotlib, and Pillow installed:

```sh
python figures/generate_phase15_plots.py
python figures/generate_complete_figures.py
```

These scripts read saved values and illustrative imagery; they do not train or invoke neural networks. Figure filenames retain stable descriptive identifiers; LaTeX assigns the displayed figure numbers.

## Evidence boundaries

The only quantitative model-comparison source is `phase13b_full_20261127_141045_379088`. No previous run is pooled with it. The detector-only, region-extraction, depth-inference, replay, and application timing scopes are distinct. Simulator FPS is explicitly labelled; independent detection, metric depth, field geospatial accuracy, and engineering severity remain unvalidated.

The archived illustration is from job `0f286074`, using the largest stored source ROI to improve readability. Its exact snapshot, timestamp, source paths, and hash are recorded in `data/illustration/provenance.json`. It is illustrative and is not used to introduce additional performance claims.

The current software review is dated 2 December 2026 and is separate from the frozen scientific results. Application code and frozen result files were not repaired or regenerated during manuscript preparation.

## Before submission

Supply the authors' confirmed affiliations and any required corresponding-author details, adapt the format/page count to a selected venue, verify authorship and redistribution permissions, and retain the disclosed limitations. This comprehensive draft is not a claim of publication acceptance or field certification.
