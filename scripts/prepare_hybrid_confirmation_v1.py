"""Rebuild local HWU partitions and compare the committed manifest, without editing frozen code."""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from yus.hybrid_confirmation import ROOT, prepare, read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true',help='Verify reconstructed data without installing local partitions')
    args=parser.parse_args()
    repo=Path.cwd();destination=repo/ROOT
    expected=read(repo/'benchmarks/hybrid-confirmation-v1-data-manifest.json')
    if destination.exists() and not args.check_only:
        raise SystemExit(f'Refusing existing local output: {destination}')
    with tempfile.TemporaryDirectory(prefix='yus-hwu-reproduction-') as temporary:
        try:
            os.chdir(temporary)
            prepare()
            if read(ROOT/'manifest.json')!=expected:
                raise ValueError('Reconstructed source/partitions differ from committed manifest')
        finally:
            os.chdir(repo)
        if not args.check_only:
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(Path(temporary)/ROOT),str(destination))
    print('Committed HWU manifest matches reconstructed data.'+(' Check only; existing outputs unchanged.' if args.check_only else ' Local partitions installed.'))


if __name__=='__main__':main()
