"""Single-device, sequential Block profiling, opt in via EXP2_DIR."""
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch


class Profile:
    def __init__(self):
        self.enabled = bool(os.getenv("EXP2_DIR"))
        self.blocks = int(os.getenv("EXP2_BLOCKS", "3")) if self.enabled else 3
        if not 1 <= self.blocks <= 28:
            raise ValueError("Expected 1 to 28 blocks")
        self.stack = []
        self.projection = None
        self.split = None

    def setup(self, args, train, val):
        if not self.enabled:
            return
        self.root = Path(os.environ["EXP2_DIR"])
        if (len(args.devices), len(train), len(val), args.model_seqlen) != (1, 896, 128, 4096):
            raise ValueError("Exp2 needs one GPU and 896 + 128 samples of length 4096")
        digest = hashlib.sha256()
        for x in train + val:
            assert x.numel() == 4096
            digest.update(x.cpu().contiguous().numpy().tobytes())
        self.meta = dict(method=self.root.name, blocks=self.blocks, gpu=torch.cuda.get_device_name(),
                         uuid=os.environ["CUDA_VISIBLE_DEVICES"], torch=torch.__version__,
                         cuda=torch.version.cuda, argv=sys.argv, data_sha256=digest.hexdigest())
        if self.root.name == "aqlm":
            other = json.loads((self.root.parent / "grvq/block0.json").read_text())
            for key in ("uuid", "data_sha256"):
                if other[key] != self.meta[key]:
                    raise ValueError(f"GRVQ and AQLM differ in {key}")

    def start(self, layer):
        if not self.enabled:
            return
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.layer = layer
        self.peak = 0
        self.events = []
        self.projection = None
        self.start_time = perf_counter()

    @contextmanager
    def stage(self, name, **info):
        if not self.enabled:
            yield
            return
        torch.cuda.synchronize()
        if name == "evd":
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        self.stack.append(0.)
        start = perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            children = self.stack.pop()
            if self.stack:
                self.stack[-1] += elapsed
            if name == "evd":
                peak = torch.cuda.max_memory_allocated()
                info.update(before_bytes=before, peak_bytes=peak, additional_bytes=peak-before,
                            split=self.split)
            self.events.append(dict(stage=name, projection=self.projection,
                                    seconds=elapsed-children, **info))

    def finish(self, stats):
        if not self.enabled:
            return
        torch.cuda.synchronize()
        total = perf_counter() - self.start_time
        peak = max(self.peak, torch.cuda.max_memory_allocated())
        assert not self.stack
        result = dict(self.meta, layer=self.layer, seconds=total, peak_bytes=peak,
                      events=self.events, stats=stats)
        path = self.root / f"block{self.layer}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, default=str))
        tmp.replace(path)
        print(f"[Exp2] {path} {total:.3f}s", flush=True)


profile = Profile()
