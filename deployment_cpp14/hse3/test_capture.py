"""Offline regression on prior physical run directories. Does not launch hardware."""
import argparse
import csv
import pathlib
import shutil
import tempfile
import tarfile
import collect

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=pathlib.Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root=pathlib.Path(temp)
        collect.CAPTURES=root/'captures'
        for i,folder in enumerate(a.runs):
            source=collect.digest(folder/'hse2.csv')
            info=collect.replay_folder(folder,root/str(i))
            assert not info['hse3_control'] and info['rows']>0
            assert all(v['replay_match'] for v in info['candidates'].values())
            assert collect.digest(folder/'hse2.csv')==source
            try:collect.replay_folder(folder,root/str(i))
            except FileExistsError:pass
            else:raise AssertionError('overwrote output')
        d=a.runs[0]
        broken=root/'broken'
        shutil.copytree(d,broken)
        with (broken/'hse2.csv').open() as f:rows=list(csv.reader(f))
        rows[1][rows[0].index('x')]='99'
        with (broken/'hse2.csv').open('w') as f:csv.writer(f).writerows(rows)
        assert not collect.collect(broken,2)
        archives=list(collect.CAPTURES.glob('*.tar.gz'))
        assert len(archives)==1
        with tarfile.open(archives[0]) as tar:
            assert 'broken/hse3_post_stop/replay_error.txt' in tar.getnames()
            assert 'broken/hse2.csv' in tar.getnames()
        assert not (collect.CAPTURES/'broken_post_stop'/'hse3_shadow.csv').exists()
    print('PASS capture regression: original data intact, no overwrite, corrupt replay archived, no hardware')
if __name__=='__main__':
    main()
