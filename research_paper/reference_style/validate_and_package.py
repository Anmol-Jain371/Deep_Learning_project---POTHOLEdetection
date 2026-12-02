"""Repository-side document QA and portable source packaging; no model execution."""
from pathlib import Path
import hashlib,json,re,zipfile

BASE=Path(__file__).resolve().parent
REPO=BASE.parent.parent
RUN='phase13b_full_20261127_141045_379088'
CANON=REPO/'runs/evaluation/phase13b'/RUN
REVIEW=Path('D:/workspace/roadvision-reference-style-review')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    bib=(BASE/'references.bib').read_text(encoding='utf-8')
    entries=re.findall(r'@\w+\{([^,]+),',bib)
    assert len(entries)==len(set(entries)), 'Duplicate bibliography keys'
    rendered=json.loads((REVIEW/'render_manifest.json').read_text())
    report={}
    used_figures=set()
    for name,job,source in [
        ('main','RoadVision_Research_Paper_Revised','main.tex'),
        ('supplement','RoadVision_Supplementary_Material','supplement.tex')]:
        text=(BASE/source).read_text(encoding='utf-8')
        labels=re.findall(r'\\label\{([^}]+)\}',text)
        refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',text)
        cites={key.strip() for group in re.findall(r'\\cite\{([^}]+)\}',text) for key in group.split(',')}
        assert len(labels)==len(set(labels)), f'{name}: duplicate label'
        assert not(set(refs)-set(labels)), f'{name}: unresolved reference'
        assert not(cites-set(entries)), f'{name}: unresolved citation'
        figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text)
        for f in figures:assert (BASE/f).is_file(),f'Missing figure {f}'
        used_figures.update(figures)
        assert 'Akash Bhagoji' in text and 'Anmol Jain' in text
        assert 'Department of MCA' in text and 'R V College of Engineering' in text
        assert 'Bengaluru, Karnataka, India' in text
        log=(BASE/(job+'.log')).read_text(errors='replace')
        blg=(BASE/(job+'.blg')).read_text(errors='replace')
        assert not re.search(r'^!',log,re.M),f'{name}: LaTeX error'
        assert not re.search(r'undefined|Overfull|Rerun to get',log),f'{name}: layout/reference warning'
        assert not re.search(r'Warning--|error message',blg),f'{name}: BibTeX warning'
        aux=(BASE/(job+'.aux')).read_text()
        pages=int(re.search(r'Output written on .*?\((\d+) pages',log).group(1))
        eqs=re.findall(r'\\newlabel\{eq:[^}]+\}\{\{([^}]+)\}',aux)
        assert rendered[name]['sha256']==sha(BASE/(job+'.pdf')),f'{name}: stale render'
        assert rendered[name]['pages']==pages,f'{name}: incomplete render'
        report[name]={
            'pages':pages,'figures':len(figures),
            'tables':len(re.findall(r'\\begin\{table\*?\}',text)),
            'algorithms':text.count(r'\begin{algorithm}'),
            'numbered_equations':len(eqs),'cited_references':len(cites),
            'sections':re.findall(r'\\section\{([^}]+)\}',text),
            'latex_errors':0,'undefined_references_or_citations':0,'overfull_boxes':0,
            'bibtex_warnings_or_errors':0,'rendered_pages':pages,'pdf_sha256':sha(BASE/(job+'.pdf')),
        }
    assert report['main']['sections']==['Introduction','Related Work','Proposed Work','Results and Discussion','Conclusion','Future Work']
    assert report['main']['cited_references']==31
    assert report['supplement']['numbered_equations']==30
    assert report['supplement']['algorithms']==5
    identity=json.loads((BASE/'PRIOR_DRAFT_IDENTITY.json').read_text())
    prior={name:sha(BASE.parent/'complete_ieee'/name)==value for name,value in identity.items()}
    assert all(prior.values()),'Preserved draft changed'
    snapshots={p.relative_to(BASE/'data').as_posix():sha(p)==sha(CANON/p.relative_to(BASE/'data'))
               for p in (BASE/'data').rglob('*') if p.is_file() and (CANON/p.relative_to(BASE/'data')).is_file()}
    assert len(snapshots)>=15 and all(snapshots.values()),'Canonical snapshot mismatch'
    g=json.loads((BASE/'data/result_geometry.json').read_text())['reference_plane_ablation']
    s=json.loads((BASE/'data/result_scheduler_temporal.json').read_text())['scheduling_ablation']
    e=s['E_budget_aware'];a=s['A_always_on']
    arithmetic={
        'geometry_speedup_3_49':round(g['C_ransac_baseline']['mean_latency_ms']/g['D_optimized_msac_ransac']['mean_latency_ms'],2)==3.49,
        'depth_call_reduction_45_33_pct':round(100*(1-e['actual_depth_calls']/a['actual_depth_calls']),2)==45.33,
        'fresh_coverage_37_28_pct':round(100*e['fresh_valid_count']/e['total_observations'],2)==37.28,
        'effective_availability_70_91_pct':round(100*(e['fresh_valid_count']+e['cached_valid_count'])/e['total_observations'],2)==70.91,
        'zero_expired_in_replay':e['expired_count']==0,
    }
    assert all(arithmetic.values()),'Headline arithmetic mismatch'
    validation={
        'date':'2026-12-02','authors':['Akash Bhagoji','Anmol Jain'],
        'shared_affiliation':'Department of MCA, R V College of Engineering, Bengaluru, Karnataka, India',
        'affiliation_confirmed_by_user':True,'emails_supplied':False,'target_venue_supplied':False,
        'canonical_run':RUN,'documents':report,'canonical_snapshot_hashes_match':snapshots,
        'headline_arithmetic_checks':arithmetic,'prior_draft_hashes_unchanged':prior,
        'reference_use':'Presentation and section structure only; no borrowed results, prose, or citations.',
        'application_code_modified':False,'new_model_training_or_benchmark_runs':False,
        'source_review':{'passed_tests':197,'additional_discovery_error_modules':1},
        'evidence_limits':['Exploratory detection','Uncalibrated relative depth','Simulated replay throughput','Disclosed software discrepancies'],
    }
    (BASE/'DOCUMENT_VALIDATION.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    names=['main.tex','supplement.tex','references.bib','README.md','build.ps1',
           'RoadVision_Research_Paper_Revised.pdf','RoadVision_Supplementary_Material.pdf',
           'SOFTWARE_REVIEW.md','verify_software_findings.py','CANONICAL_RESULT_INDEX.csv',
           'PRIOR_DRAFT_IDENTITY.json','DOCUMENT_VALIDATION.json',
           'figures/generate_complete_figures.py','figures/generate_revised_figures.py','figures/fig2_annulus_core.tex']
    files={BASE/p for p in names}|{BASE/p for p in used_figures}|{p for p in (BASE/'data').rglob('*') if p.is_file()}
    files=sorted(files,key=lambda p:p.relative_to(BASE).as_posix())
    manifest={'canonical_run':RUN,'files':[{'path':p.relative_to(BASE).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]}
    manifest_path=BASE/'PACKAGE_MANIFEST.json'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    archive=BASE/'RoadVision_Revised_Source.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files+[manifest_path]:z.write(p,p.relative_to(BASE).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None,'ZIP CRC error'
        for item in manifest['files']:
            assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256'],item['path']
    print(json.dumps({'documents':report,'canonical_files_matched':len(snapshots),
                      'prior_draft_unchanged':all(prior.values()),'headline_checks_passed':all(arithmetic.values()),
                      'archive_files':len(files)+1,'archive_bytes':archive.stat().st_size},indent=2))

if __name__=='__main__':main()
