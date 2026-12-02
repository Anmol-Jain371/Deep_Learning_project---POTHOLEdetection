"""Optional CPU/stub reproductions; run against the full project, not a new benchmark."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo-root',type=Path,required=True)
    args=parser.parse_args()
    root=args.repo_root.resolve()
    if not (root/'roadvision_v2/pipeline.py').is_file():
        parser.error('repo-root must identify the full RoadVision project')
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'tests'))
    import numpy as np
    import torch
    from test_roadvision_v2_pipeline import (
        _build_pipeline_no_gpu,_black_frame,_make_fake_yolo_result_with_det,
    )
    from experiments.phase13.detection_evaluation import _resolve_split_image_paths
    from roadvision_v2.pipeline import RoadVisionV2Pipeline
    from roadvision_v2.config import DepthConfig
    from experiments.depth_model_comparison import DepthAnythingV2SmallAdapter

    pipeline=_build_pipeline_no_gpu()
    pipeline._yolo.track.return_value=_make_fake_yolo_result_with_det(tid=7)
    a,_=pipeline.process_frame(_black_frame(),0,0.0)
    first=pipeline._cache.get_entry(7).track_generation_id
    b,_=pipeline.process_frame(_black_frame(),30,1.0)
    second=pipeline._cache.get_entry(7).track_generation_id
    print('Track identity:',{'internal':[first,second],
          'exported':[a[0].detection.track_generation_id,b[0].detection.track_generation_id],
          'merged_history':len(pipeline._track_obs_history[7])})
    yaml=root/'dataset_unified/data.yaml'
    print('Resolved fixed-point images:',{s:len(_resolve_split_image_paths(str(yaml),s)) for s in ['val','test']})

    class TinyDepth(torch.nn.Module):
        def __init__(self):
            super().__init__();self.conv=torch.nn.Conv2d(3,1,1)
        def image2tensor(self,image,input_size):
            return torch.zeros(1,3,14,14,dtype=torch.float32),image.shape[:2]
        def forward(self,x):
            return self.conv(x)[:,0]
    def make_adapter(**kwargs):
        adapter=DepthAnythingV2SmallAdapter.__new__(DepthAnythingV2SmallAdapter)
        adapter.device=kwargs['device'];adapter.input_size=kwargs['input_size']
        adapter.use_fp16=bool(kwargs['use_fp16'] and adapter.device=='cuda')
        adapter.model=TinyDepth().eval()
        return adapter
    p=RoadVisionV2Pipeline.__new__(RoadVisionV2Pipeline)
    p.device='cpu';p._depth_load_error=None
    with patch('roadvision_v2.pipeline._import_depth_adapters',return_value=(None,make_adapter)):
        p._load_depth_model(DepthConfig(enabled=True,model_id='depth_anything_v2_small',
                                       input_size=336,precision='fp16_weights'))
    depth,_=p._run_depth_inference(np.zeros((14,14,3),dtype=np.uint8))
    print('CPU precision path:',{'map_available':depth is not None,'error':p._last_depth_error})


if __name__=='__main__':
    main()
