"""Optional exact native DP on feasible cell/time states.

The dense reference remains available when a native compiler/library cannot
be loaded. The native recurrence retains the reference's integer event costs,
terminal goal, action order and earliest-arrival tie rule.
"""
from __future__ import annotations

import ctypes
import hashlib
import shutil
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
_FUNCTION = None
_UNAVAILABLE = False


def load_kernel():
    """Load a source-addressed native library, or return None if unavailable."""
    global _FUNCTION, _UNAVAILABLE
    if _UNAVAILABLE:
        return None
    if _FUNCTION is None:
        source = HERE / 'sparse_kernel.cpp'
        dependencies = (source, HERE / 'compact_kernel.cpp', HERE / 'compact_layout.hpp')
        stamp = hashlib.sha256(b''.join(path.read_bytes() for path in dependencies)).hexdigest()[:20]
        destination = Path(tempfile.gettempdir()) / f'risk_aware_dp_sparse_{stamp}.so'
        if not destination.exists():
            compiler = shutil.which('g++')
            if compiler is None:
                _UNAVAILABLE = True
                return None
            try:
                with tempfile.TemporaryDirectory(prefix='planner_sparse_build_') as directory:
                    output = Path(directory) / 'kernel.so'
                    subprocess.run([compiler, '-O3', '-std=c++17', '-shared', '-fPIC',
                                    str(source), '-o', str(output)], check=True,
                                   capture_output=True, text=True)
                    output.replace(destination)
            except (OSError, subprocess.CalledProcessError):
                _UNAVAILABLE = True
                return None
        try:
            library = ctypes.CDLL(str(destination))
        except OSError:
            _UNAVAILABLE = True
            return None
        function = library.sparse_plan
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        function.argtypes = [i32, i32, u8, i32, i64, f64]
        function.restype = ctypes.c_int
        function._library = library
        _FUNCTION = function
    return _FUNCTION


def sparse_plan(scenarios, start, goal, shape, allowed_states=None, horizon=None):
    """Return an exact no-wait route, or None when the native backend is absent."""
    before = time.perf_counter()
    h = np.asarray(scenarios)
    if h.ndim != 4 or h.shape[-1] != 2 or not h.shape[0] or not h.shape[2]:
        raise ValueError('Expected nonempty scenario x human x time x xy')
    height, width = map(int, shape)
    if height <= 0 or width <= 0 or width*height >= np.iinfo(np.int32).max:
        raise ValueError('Grid dimensions exceed supported integer range')
    if not np.issubdtype(h.dtype, np.integer):
        if not np.all(np.isfinite(h)) or not np.all(h == np.floor(h)):
            raise ValueError('Forecast positions must be integer grid coordinates')
    if (np.any(h[..., 0]<0) or np.any(h[..., 0]>=width) or
            np.any(h[..., 1]<0) or np.any(h[..., 1]>=height)):
        raise ValueError('Forecast leaves the grid')
    n, humans, frames, _ = h.shape
    if max(n, humans, frames) >= np.iinfo(np.int32).max:
        raise ValueError('Forecast dimensions exceed supported integer range')
    horizon = frames-1 if horizon is None else int(horizon)
    if horizon < 0 or horizon >= frames:
        raise ValueError('Requested horizon exceeds forecasts')
    if n*humans*max(horizon,1) >= np.iinfo(np.int64).max//4:
        raise ValueError('Event count exceeds supported integer range')
    if horizon >= np.iinfo(np.int32).max:
        raise ValueError('Forecast horizon exceeds supported integer range')
    allowed = np.ones(height*width,dtype=np.uint8)
    if allowed_states is not None:
        allowed[:] = 0
        for x,y in allowed_states:
            if not (0<=x<width and 0<=y<height):
                raise ValueError('Allowed state outside grid')
            if int(x) != x or int(y) != y:
                raise ValueError('Allowed states must be integer grid cells')
            x,y = int(x),int(y)
            allowed[y*width+x] = 1
    def cell(point):
        x,y = map(int,point)
        if not (0<=x<width and 0<=y<height) or not allowed[y*width+x]:
            raise ValueError('Start/goal must be allowed grid cells')
        return y*width+x
    source,target = cell(start),cell(goal)
    if source == target:
        return {'path':[tuple(start)],'steps':0,'forecast_total_conflicts':0,
                'forecast_expected_conflicts':0.,'allow_wait':False,
                'histogram_seconds':0.,'dp_seconds':time.perf_counter()-before}
    function = load_kernel()
    if function is None:
        return None
    meta = np.asarray([n,humans,frames,width,height,horizon,source,target],dtype=np.int32)
    encoded = np.ascontiguousarray(h,dtype=np.int32)
    output = np.empty(horizon+1,dtype=np.int32)
    stats = np.empty(3,dtype=np.int64)
    timing = np.empty(3,dtype=np.float64)
    status = function(meta,encoded,allowed,output,stats,timing)
    if status == 1:
        raise ValueError('No route reaches the goal within the prediction horizon')
    if status == 3:
        raise MemoryError('Native sparse planner could not allocate its state arrays')
    if status:
        raise RuntimeError(f'Native sparse planner failed: {status}')
    steps,total,nodes = map(int,stats)
    path=[(int(v%width),int(v//width)) for v in output[:steps+1]]
    return {'path':path,'steps':steps,'forecast_total_conflicts':total,
            'forecast_expected_conflicts':total/n,'allow_wait':False,
            'histogram_seconds':float(timing[1]),'dp_seconds':float(timing[2]),
            'layout_seconds':float(timing[0]),'sparse_states':nodes,
            'total_seconds':time.perf_counter()-before}
