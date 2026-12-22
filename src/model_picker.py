"""Local policy choices. A running decoder retains its instance until it returns."""
import os
from pathlib import Path
from rua_policy import (Qwen, InternVL, SmolVLM, GroundedQwen, GroundedInternVL, Hybrid)

# The first three entries are the independent checkpoints.
POLICIES={
    'qwen': ('Qwen3-VL 2B', Qwen),
    'internvl': ('InternVL3 1B', InternVL),
    'smolvlm': ('SmolVLM 500M', SmolVLM),
    'qwen-rgb': ('Qwen3-VL + RGB', GroundedQwen),
    'internvl-rgb': ('InternVL3 + RGB', GroundedInternVL),
    'hybrid': ('规则 + Qwen3-VL', Hybrid),
    'rules': ('指令规则', None),
    'rgb': ('RGB 按目标颜色', None),
}
OPTIONS=tuple(POLICIES)


def make_policy(name):
    cls=POLICIES[name][1]
    return cls() if cls else name


def available(name):
    cls=POLICIES[name][1]
    if cls is None:
        return True
    folder=Path('assets')/cls.folder
    files=[folder/(stem+'.gguf') for stem in (cls.model,cls.projector)]
    return os.access('.runtime/bin/llama-mtmd-cli',os.X_OK) and all(
        p.is_file() and os.access(p,os.R_OK) and p.stat().st_size for p in files)


class ModelPicker:
    def __init__(self,initial):
        self.selected=initial
        self.cursor=None
        self.enabled={name:available(name) for name in OPTIONS}

    def toggle(self):
        if self.cursor is None:
            self.enabled={name:available(name) for name in OPTIONS}
            self.cursor=OPTIONS.index(self.selected)
        else:
            self.cursor=None

    def move(self,direction):
        for _ in OPTIONS:
            self.cursor=(self.cursor+direction)%len(OPTIONS)
            if self.enabled[OPTIONS[self.cursor]]:
                break

    def select(self,index):
        name=OPTIONS[index]
        if self.cursor is not None and self.enabled[name]:
            self.selected=name
            self.cursor=None
