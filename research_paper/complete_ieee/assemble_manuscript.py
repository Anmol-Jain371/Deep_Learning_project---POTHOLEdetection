"""Assemble the expanded manuscript without changing application or frozen evidence."""
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'phase15_ieee'/'RoadVision_IEEE_Research_Paper_Final.tex'
text=SOURCE.read_text(encoding='utf-8')
text=text.replace(r'\author{Author names and affiliations to be confirmed}',r'\author{Akash Bhagoji and Anmol Jain}')
text=text.replace(r'\urlstyle{same}',r'\urlstyle{same}'+'\n'+r'\hypersetup{pdftitle={RoadVision AI: Budget-Aware Monocular Pothole Assessment},pdfauthor={Akash Bhagoji and Anmol Jain}}'+'\n'+r'\setlength{\emergencystretch}{1.5em}')
text=text.replace(r'\begin{document}',r'''\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{12pt}
\setlength{\@dblfptop}{0pt}
\setlength{\@dblfpsep}{12pt}
\makeatother

\raggedbottom
\renewcommand{\IEEEbibitemsep}{2pt}

\begin{document}''')
text=text.replace('The remaining sections review related work, describe the proposed methodology and system architecture, formulate its algorithms, and analyze the available experimental evidence.',
                  'The remaining sections review related work, describe the methodology and architecture, formulate the algorithms, document the inspection application, and examine experimental evidence and implementation limitations. Appendices provide notation, effective parameters, artifact traceability, and the requirements for physical validation.')
text=text.replace(r'\subsection{Monocular Depth and Pavement Geometry}',
 r'''RDD2020~\cite{Arya2021RDD2020} supplies further context for image-based road-damage benchmarking. Its existence does not make the project-specific unified split an untouched evaluation dataset: capture identity, repeated imagery, and the history of model selection still determine independence.

\subsection{Monocular Depth and Pavement Geometry}''')
text=text.replace(r'\subsection{Robust Estimation and Adaptive Video Inference}',
 r'''Metric3D~\cite{Yin2023Metric3D} explicitly addresses camera-related metric ambiguity. Video Depth Anything~\cite{Chen2025VDA} introduces temporal modeling for long-video depth, while RollingDepth~\cite{Ke2025VideoDepth} combines multi-frame estimation with alignment. These works demonstrate that metric scale and temporal consistency are substantial modeling problems in their own right. RoadVision uses neither metric-depth training nor a temporally trained depth backbone; its cache reuses a scalar regional measurement and does not reconstruct a coherent depth map for skipped frames.

\subsection{Robust Estimation and Adaptive Video Inference}''')
text=text.replace(r'\subsection{Measurement Quality and Research Gap}',
 r'''Locally optimized RANSAC~\cite{Chum2003LO} and USAC~\cite{Raguram2013USAC} establish broader frameworks for robust estimation and refinement. RoadVision's bounded affine fitting is a task-specific implementation, without a claim to replace these general estimators. Reducto~\cite{Li2020Reducto} adapts filtering for resource-efficient video analytics; in contrast, the present scheduling evaluation explicitly reports the age and availability of relative geometry, rather than treating every retained scalar as a new observation.

\subsection{Measurement Quality and Research Gap}''')
text=text.replace("A track's identity is augmented by a generation identifier to prevent historical measurements being attached to unrelated candidates when identifiers are reused.",
 "The depth cache augments a track ID with an internal generation identifier when continuity fails. The intended design isolates generations, but the reviewed pipeline does not propagate that generation consistently into exported identity and quality history; Section~\\ref{sec:software_audit} documents the resulting limitation.")
text=text.replace('Dashed paths denote temporal feedback. This is a conceptual diagram, not an experimental image.',
 'The scheduler uses prior track state in making its decision. This is a conceptual diagram, not an experimental image; the identity-propagation limitation is discussed in Section~\\ref{sec:software_audit}.')
text=text.replace('wall-clock age-limited','source-timestamp age-limited')
text=text.replace(r'\subsection{Reference Sampling and Robust Surface Fitting}',
 r'''\subsection{Relative Geometry and Scale Ambiguity}
The geometric quantity is a signed residual in the backbone's inverse-depth representation. Under the idealized positive affine remapping $D'=aD+b$, $a>0$, and an unchanged reference/inlier set, an affine reference model transforms as $\hat d'=a\hat d+b$, giving
\begin{equation}
r'=\hat d'-D'=a(\hat d-D)=ar.
\label{eq:affine_residual}
\end{equation}
An additive offset cancels, but multiplicative scale remains. If both score and reference-noise scale transform by $a$, their ratio is unchanged away from fixed numerical floors. Actual sampling, robust thresholds, image content, and inlier selection can change between frames, so this conditional algebraic property is not a guarantee of complete cross-model or temporal invariance. Raw values from MiDaS and DAv2 are not directly comparable, and no scale is converted to physical units in V2.

\subsection{Reference Sampling and Robust Surface Fitting}''')
text=text.replace(r'\section{Results and Discussion}',
                  r'\input{sections/additional_algorithms}'+'\n\n'+r'\FloatBarrier'+'\n'+r'\input{sections/implementation}'+'\n\n'+r'\FloatBarrier'+'\n'+r'\input{sections/experimental_design}'+'\n\n'+r'\FloatBarrier'+'\n'+r'\section{Results and Discussion}')
text=text.replace('On a 25-step synthetic step trace', 'Figure~\\ref{fig:temporal_tradeoff} visualizes the smoothing--responsiveness trade-off. On a 25-step synthetic step trace')
text=text.replace(r'\subsection{Negative Controls, Limitations, and Reproducibility}',
 r'''\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig8_temporal_tradeoff.pdf}
\caption{Synthetic temporal ablation from the canonical run. Reduced step-to-step variation comes with a slower response to an abrupt target change. The target is a constructed relative signal, not field depth.}
\label{fig:temporal_tradeoff}
\end{figure}

\subsection{Negative Controls and Downstream Workflow Checks}''')
start=text.index('In accordance with transparent scientific reporting')
end=text.index(r'\section{Conclusion}',start)
text=text[:start]+r'''The archived GPS fixtures merged one duplicate timestamp, interpolated at 0.5~s, rejected an unsupported gap at 3.0~s, and produced a 9.969~m Haversine separation in the nominal 10~m fixture. Three synthetic clusters were formed, with a maximum diameter of 13.343~m; unknown provenance required review. These are deterministic fixture checks, not field localization error statistics. Maintenance fixtures exercised persistent review creation (HTTP 201), duplicate rejection (409), and update history, while two verification flags remained false. Their contract mismatches and the separate source review are detailed in Section~\ref{sec:software_audit}.

\FloatBarrier
\input{sections/software_audit}

'''+text[end:]
text=text.replace('providing a rigorous foundation for future physically calibrated road inspection systems.',
                  'supporting further investigation of resource-aware road screening. The source audit also identifies identity-propagation, CPU precision, evaluation-path, and latency-feedback discrepancies that must be resolved before making stronger integrated-system claims.')
text=text.replace('Future work should prioritize collecting',
                  'An engineering revision should first align exported generations with internal cache generations, make CPU precision consistent, reconcile runtime and replay latency feedback, repair fixed-operating-point path resolution, and restore complete regression discovery. These repairs should be versioned separately from the frozen evidence and followed by new measurements rather than relabeling archived outputs. Future scientific work should prioritize collecting')
text=text.replace(r'\bibliographystyle{IEEEtran}',r'\FloatBarrier'+'\n'+r'\input{sections/appendices}'+'\n\n'+r'\FloatBarrier'+'\n'+r'\bibliographystyle{IEEEtran}')
text=text.replace(r'\FloatBarrier', '')
text=text.replace(r'\bibliographystyle{IEEEtran}',r'''\twocolumn
% Restore a full text column after flushing double-column appendix floats.
\makeatletter
\global\@colht=\textheight
\global\@colroom=\textheight
\global\vsize=\textheight
\makeatother
\bibliographystyle{IEEEtran}''')
text=text.replace('zero expired observations. These findings',
                  'zero expired observations. A separate source review identifies incomplete exported-generation isolation and runtime/replay feedback differences. These findings')
(BASE/'RoadVision_Research_Paper.tex').write_text(text,encoding='utf-8')
print('Assembled expanded manuscript.')
