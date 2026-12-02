"""Validate the document/evidence snapshot and create a portable manuscript archive."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

BASE=Path(__file__).resolve().parent
REPO=BASE.parent.parent
RUN_ID='phase13b_full_20261127_141045_379088'
CANON=REPO/'runs/evaluation/phase13b'/RUN_ID


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expand(path):
    text=path.read_text(encoding='utf-8')
    return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(BASE/(m.group(1)+'.tex')),text)


def scalars(value,path=''):
    if isinstance(value,dict):
        for key,child in value.items():
            if key in {'per_trial_timings','qualitative_exploratory_proposals'}:
                continue
            yield from scalars(child,path+'.'+key if path else key)
    elif isinstance(value,list):
        for i,child in enumerate(value):
            yield from scalars(child,f'{path}[{i}]')
    else:
        yield path,value


def main():
    text=expand(BASE/'RoadVision_Research_Paper.tex')
    bib=(BASE/'references.bib').read_text(encoding='utf-8')
    cited={k.strip() for match in re.findall(r'\\cite\{([^}]+)\}',text) for k in match.split(',')}
    entries=re.findall(r'@\w+\{([^,]+),',bib)
    assert not (cited-set(entries)), 'Missing bibliography definitions'
    assert len(entries)==len(set(entries)), 'Duplicate bibliography keys'
    labels=re.findall(r'\\label\{([^}]+)\}',text)
    assert len(labels)==len(set(labels)), 'Duplicate labels'
    refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
    assert not (set(refs)-set(labels)), 'Unresolved source references'
    for figure in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):
        assert (BASE/figure).is_file(), f'Missing figure: {figure}'
    assert r'\author{Akash Bhagoji and Anmol Jain}' in text

    log=(BASE/'RoadVision_Research_Paper.log').read_text(encoding='utf-8',errors='replace')
    blg=(BASE/'RoadVision_Research_Paper.blg').read_text(encoding='utf-8',errors='replace')
    assert not re.search(r'^!',log,re.M), 'LaTeX error'
    assert not re.search(r'(?:Citation|Reference).*undefined|There were undefined',log), 'Undefined references'
    assert 'Overfull' not in log, 'Overfull boxes require layout review'
    assert not re.search(r'Warning--|error message',blg), 'BibTeX warning/error'
    pages=int(re.search(r'Output written on .*?\((\d+) pages',log).group(1))
    aux=(BASE/'RoadVision_Research_Paper.aux').read_text(encoding='utf-8')
    equations=re.findall(r'\\newlabel\{eq:[^}]+\}\{\{([^}]+)\}',aux)

    snapshot_checks={}
    for path in sorted((BASE/'data').glob('*')):
        if path.is_file() and (CANON/path.name).is_file():
            snapshot_checks[path.name]=sha(path)==sha(CANON/path.name)
    assert snapshot_checks and all(snapshot_checks.values()), 'Canonical snapshot differs'

    geometry=json.loads((BASE/'data/result_geometry.json').read_text())
    schedule=json.loads((BASE/'data/result_scheduler_temporal.json').read_text())
    g=geometry['reference_plane_ablation']
    e=schedule['scheduling_ablation']['E_budget_aware']
    a=schedule['scheduling_ablation']['A_always_on']
    checks={
        'region_speedup_3_49':round(g['C_ransac_baseline']['mean_latency_ms']/g['D_optimized_msac_ransac']['mean_latency_ms'],2)==3.49,
        'call_reduction_45_33_pct':round(100*(1-e['actual_depth_calls']/a['actual_depth_calls']),2)==45.33,
        'availability_70_91_pct':round(100*(e['fresh_valid_count']+e['cached_valid_count'])/e['total_observations'],2)==70.91,
        'fresh_coverage_37_28_pct':round(100*e['fresh_valid_count']/e['total_observations'],2)==37.28,
        'zero_expired_in_replay':e['expired_count']==0,
    }
    assert all(checks.values()), 'Headline arithmetic mismatch'
    with (BASE/'CANONICAL_RESULT_INDEX.csv').open('w',newline='',encoding='utf-8') as out:
        writer=csv.writer(out);writer.writerow(['run_id','result_file','json_path','value'])
        for path in sorted((BASE/'data').glob('result_*.json')):
            for key,value in scalars(json.loads(path.read_text())):
                writer.writerow([RUN_ID,path.name,key,json.dumps(value,ensure_ascii=False)])

    review=Path('D:/workspace/roadvision-paper-review/render_manifest.json')
    render=json.loads(review.read_text()) if review.is_file() else {}
    assert render.get('pdf_sha256')==sha(BASE/'RoadVision_Research_Paper.pdf'), 'Latest PDF not rendered'
    assert render.get('pages_rendered')==pages, 'Incomplete page rendering'
    validation={
        'authors':['Akash Bhagoji','Anmol Jain'],'canonical_run':RUN_ID,
        'pages':pages,'figures':len(re.findall(r'\\includegraphics',text)),
        'tables':len(re.findall(r'\\begin\{table\*?\}',text)),
        'algorithms':len(re.findall(r'\\begin\{algorithm\}',text)),
        'numbered_equations':len(equations),'cited_references':len(cited),
        'latex_errors':0,'undefined_citations_or_references':0,'overfull_boxes':0,
        'bibtex_warnings_or_errors':0,
        'canonical_snapshot_hashes_match':snapshot_checks,'headline_arithmetic_checks':checks,
        'rendered_pdf_sha256':render['pdf_sha256'],'pages_rendered':pages,
        'source_review_date':'2026-12-02','source_test_review':{'passed':197,'additional_discovery_errors':1},
        'affiliations_supplied':False,'target_venue_supplied':False,
        'application_code_modified':False,'new_model_training_or_benchmark_runs':False,
        'limitations':'Exploratory detection; relative depth only; simulated scheduler throughput; disclosed software defects.',
    }
    (BASE/'DOCUMENT_VALIDATION.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    keep=['RoadVision_Research_Paper.pdf','RoadVision_Research_Paper.tex','references.bib','README.md',
          'SOFTWARE_REVIEW.md','verify_software_findings.py','build.ps1','DOCUMENT_VALIDATION.json',
          'CANONICAL_RESULT_INDEX.csv']
    files=[BASE/name for name in keep]
    files+=list((BASE/'sections').glob('*.tex'))
    files+=list((BASE/'figures').glob('*.pdf'))
    files+=list((BASE/'figures').glob('*.py'))
    files.append(BASE/'figures/fig2_annulus_core.tex')
    files += [p for p in (BASE/'data').rglob('*') if p.is_file()]
    files=sorted(set(files),key=lambda p:p.relative_to(BASE).as_posix())
    manifest={'canonical_run':RUN_ID,'files':[{'path':p.relative_to(BASE).as_posix(),
             'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]}
    manifest_path=BASE/'PACKAGE_MANIFEST.json'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    archive=BASE/'RoadVision_Research_Paper_Source.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as out:
        for path in files+[manifest_path]:
            out.write(path,path.relative_to(BASE).as_posix())
    with zipfile.ZipFile(archive) as check:
        assert check.testzip() is None
        for item in manifest['files']:
            assert hashlib.sha256(check.read(item['path'])).hexdigest()==item['sha256']
    print(json.dumps({'validation':validation,'archive_bytes':archive.stat().st_size,
                      'archive_files':len(files)+1},indent=2))


if __name__=='__main__':
    main()
