"""Download the CL-Splats dataset (Hugging Face: ackermannj/cl-splats-dataset, pinned revision) to data/cl-splats-dataset.

usage: python scripts/download_cl_splats.py [--output data/cl-splats-dataset]
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO, REVISION = 'ackermannj/cl-splats-dataset', '9011346e79bdf99c3ea5b5ed047e1569e87a4017'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'data/cl-splats-dataset')
    a = p.parse_args()
    snapshot_download(repo_id=REPO, repo_type='dataset', revision=REVISION, local_dir=str(a.output), max_workers=4)
    print('done:', a.output)
