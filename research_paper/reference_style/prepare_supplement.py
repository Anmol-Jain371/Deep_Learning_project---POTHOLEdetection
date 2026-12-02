"""Prepare supplementary detail from the preserved comprehensive manuscript."""
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'complete_ieee'
old=(OLD/'RoadVision_Research_Paper.tex').read_text(encoding='utf-8')
method=old[old.index(r'\section{Algorithms and Mathematical Formulation}'):old.index(r'\input{sections/implementation}')]
method=method.replace(r'\section{Algorithms and Mathematical Formulation}',r'\section{Detailed Geometric and Temporal Methods}')
sections=[method]
for name in ['implementation.tex','experimental_design.tex','extended_results.tex','software_audit.tex','appendices.tex']:
    sections.append((BASE/'sections'/name).read_text(encoding='utf-8').replace(r'\appendices',''))
body='\n\n'.join(sections)
body=body.replace(r'\input{sections/additional_algorithms}',(BASE/'sections/additional_algorithms.tex').read_text(encoding='utf-8'))
for command in ['ref','eqref']:
    for label,value in {'sec:results':'IV of the main paper','sec:methodology':'III of the main paper','tab:detector':'II of the main paper'}.items():
        body=body.replace('\\'+command+'{'+label+'}',value)

preamble=r'''\documentclass[journal]{IEEEtran}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithm,algorithmic}
\usepackage{graphicx,booktabs,array,microtype,url}
\usepackage[hidelinks]{hyperref}
\DeclareMathOperator*{\argmaxlex}{arg\,lex\,max}
\urlstyle{same}
\setlength{\emergencystretch}{1.5em}
\raggedbottom
\renewcommand{\IEEEbibitemsep}{1.5pt}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theequation}{S\arabic{equation}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S-\Roman{table}}
\renewcommand{\thealgorithm}{S\arabic{algorithm}}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{10pt}
\setlength{\@dblfptop}{0pt}
\setlength{\@dblfpsep}{10pt}
\makeatother
\hypersetup{pdftitle={RoadVision AI: Supplementary Methods and Reproducibility},pdfauthor={Akash Bhagoji and Anmol Jain}}
\begin{document}
\title{RoadVision AI: Supplementary Methods and Reproducibility}
\author{Akash Bhagoji and Anmol Jain\\Department of MCA, R V College of Engineering\\Bengaluru, Karnataka, India}
\maketitle
\noindent\textbf{Companion to the main paper.} This supplement retains the detailed derivations, five algorithm listings, implementation workflow, effective parameters, source-level audit, and evidence map supporting the revised six-section paper. Its section, equation, figure, and algorithm numbers carry an S prefix; references to main-paper sections/tables are stated explicitly.

The adopted detector, tracker, depth backbones, and consensus principles follow established work~\cite{Ultralytics2023YOLOv8,Zhang2022ByteTrack,Yang2024DAv2,Ranftl2022MiDaS,Fischler1981RANSAC,Torr2000MLESAC}. The canonical result source remains \path{phase13b_full_20261127_141045_379088}. No application fixes, model training, or benchmark reruns were performed for this revision.

For the notation below, $I_t$ is a frame at source time $\tau_t$, $D_t$ its uncalibrated inverse-depth map, $B_{t,k}$ a candidate box, and $\mathcal T_t$ the active associated tracks. The exported-generation and latency-feedback discrepancies described in the source review constrain the intended integrated design.

'''
ending=r'''
\bibliographystyle{IEEEtran}
{\sloppy\bibliography{references}}
\end{document}
'''
text=preamble+body+ending
labels=re.findall(r'\\label\{([^}]+)\}',text)
refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
missing=sorted(set(refs)-set(labels))
if missing: raise RuntimeError('Unresolved supplement labels: '+str(missing))
(BASE/'supplement.tex').write_text(text,encoding='utf-8')
print('Supplement assembled with',len(labels),'resolved labels.')
