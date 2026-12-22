"""Create a deterministic local source archive. Never read the Git index or push."""
from hashlib import sha256
from pathlib import Path
import gzip
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['README.md','NOTICE.md','LICENSE','requirements.txt','requirements.lock','run','start.sh',
       '.gitignore','.gitattributes','assets/SHA256SUMS','docs/studio.png',
       'scripts/setup.sh','scripts/build-decoder.sh','scripts/assets.py','scripts/plot_drives.py',
       'scripts/report.py','scripts/latency.py','scripts/package.py','reports/latency.json','reports/README.md','reports/tables.md','reports/outcomes.svg',
       'reports/summary.json','reports/protocol.json','reports/episodes.csv','reports/episodes.jsonl.gz']
PATTERNS=['docs/*.md','src/*.py','tests/test_*.py','assets/*/LICENSE*','assets/*/SHA256SUMS']
BANNED=(b'/'+b'home/',b'/'+b'Users/',b'-----BEGIN '+b'PRIVATE KEY-----')


def collect():
    names=set(FILES)
    for pattern in PATTERNS:
        names.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    for line in (ROOT/'assets/SHA256SUMS').read_text().splitlines():
        digest,rel=line.split()
        if rel.startswith('assets/g1/'):
            if sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'G1 checksum mismatch: {rel}')
            names.add(rel)
    for name in sorted(names):
        p=ROOT/name
        if not p.is_file() or p.resolve()!=p or p.stat().st_size>10_000_000:
            raise ValueError(f'Invalid release member: {name}')
        if p.suffix in ('.gguf','.onnx','.log','.pyc'):
            raise ValueError('Excluded artifact')
        b=p.read_bytes()
        if p.suffix=='.gz':
            b=gzip.decompress(b)
        if any(token in b for token in BANNED):
            raise ValueError(f'Unexpected local data: {name}')
        if name.endswith('.md'):
            for dest in re.findall(r'\]\(([^)]+)\)',b.decode()):
                path=dest.split('#')[0]
                if path and not path.startswith(('https://','http://')):
                    ref=(p.parent/path).resolve().relative_to(ROOT).as_posix()
                    if ref not in names:
                        raise ValueError(f'Bad relative link in {name}: {dest}')
    return sorted(names)


def main():
    names=collect()
    folder=ROOT/'dist'
    folder.mkdir(exist_ok=True)
    dest=folder/'G1-RUA-Bench.zip'
    with zipfile.ZipFile(dest.with_suffix('.part'),'w') as z:
        for name in names:
            info=zipfile.ZipInfo('G1-RUA-Bench/'+name)
            info.create_system=3
            mode=0o100755 if name=='run' or name.endswith('.sh') else 0o100644
            info.external_attr=mode<<16
            z.writestr(info,(ROOT/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    dest.with_suffix('.part').replace(dest)
    dest.with_suffix('.zip.sha256').write_text(sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
    print(f'{len(names)} files, {dest.stat().st_size} bytes, dist/{dest.name}')


if __name__=='__main__':
    main()
