"""Fetch only public, revision-pinned files. Validate before installing."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'sonic': ('nvidia/GEAR-SONIC', '6733128a3d8a523b1418b06bca3cdf61c8b0987f'),
    'qwen': ('unsloth/Qwen3-VL-2B-Instruct-GGUF', '8dcb98e52a1d1d02dce9249e5ab15bae8121c666'),
    'internvl': ('ggml-org/InternVL3-1B-Instruct-GGUF', 'c622c04f3b46dc8ef733ca64ffb25a800c4041cc'),
    'smolvlm': ('ggml-org/SmolVLM-500M-Instruct-GGUF', '72e986006ef53e37cdd3f6d4241c90b0f01df376'),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def install(rel, expected, source, check):
    target = ROOT / rel
    group = rel.parts[1]
    if target.is_file():
        if digest(target) != expected:
            raise SystemExit(f'Checksum mismatch, inspect existing file: {rel}')
        return
    if check or group not in SOURCES:
        raise SystemExit(f'Missing file: {rel}')
    target.parent.mkdir(exist_ok=True, parents=True)
    print('Installing', rel, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        part = Path(temp) / 'download'
        if source:
            shutil.copyfile(source / rel, part)
        else:
            repo, revision = SOURCES[group]
            url = f'https://huggingface.co/{repo}/resolve/{revision}/{rel.name}'
            with urllib.request.urlopen(url, timeout=120) as response, part.open('wb') as out:
                shutil.copyfileobj(response, out, length=1024*1024)
        if digest(part) != expected:
            raise SystemExit(f'Invalid asset: {rel}')
        part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['base','all','qwen','internvl','smolvlm'], default='base', nargs='?')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--from-dir', type=Path, help='offline source root containing assets/')
    args = parser.parse_args()
    manifests = [ROOT / 'assets/SHA256SUMS']
    for name in ('qwen','internvl','smolvlm'):
        if args.profile in (name, 'all'):
            manifests.append(ROOT / 'assets' / name / 'SHA256SUMS')
    count = 0
    for manifest in manifests:
        for line in manifest.read_text().splitlines():
            expected, filename = line.split()
            rel = Path(filename)
            if rel.parts[:1] != ('assets',) or '..' in rel.parts or rel.parts[1] not in (*SOURCES,'g1'):
                raise SystemExit('Invalid manifest path')
            install(rel, expected, args.from_dir, args.check)
            count += 1
    print(f'Checked {count} files')


if __name__ == '__main__':
    main()
