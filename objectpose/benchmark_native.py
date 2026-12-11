"""Compare native and NumPy geometry on a fixed real LM-O frame."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from objectpose.bop import Scene
from objectpose.native import NativeGeometry
from objectpose.registration import Registrar, visible_depth_score

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("native_library", type=Path)
    args = parser.parse_args()
    root = args.root
    scene = Scene(root / 'test' / '000002')
    camera, depth = scene.depth(307)
    obj, pose, mask, _ = scene.instance(307, 0)
    native = NativeGeometry(args.native_library)
    cad_points = Registrar(root / 'models' / f'obj_{obj:06}.ply').dense_points
    functions = {
        'numpy_backprojection': lambda: camera.backproject(depth, mask),
        'cpp_backprojection': lambda: native.backproject(camera, depth, mask),
        'numpy_depth_score': lambda: visible_depth_score(cad_points, pose, camera, depth, mask, 6.0),
        'cpp_depth_score': lambda: native.visible_score(cad_points, pose, camera, depth, mask, 6.0),
    }
    np.testing.assert_allclose(functions['numpy_backprojection'](), functions['cpp_backprojection'](), atol=1e-10)
    assert functions['numpy_depth_score']() == functions['cpp_depth_score']()

    for fn in functions.values():
        for _ in range(20):
            fn()
    timings = {name: [] for name in functions}
    for _ in range(150):
        for name, callback in functions.items():
            ts = time.perf_counter_ns()
            callback()
            timings[name].append(time.perf_counter_ns() - ts)
    result = {
        'scene': 2, 'frame': 307, 'object': obj,
        'cad_points': len(cad_points), 'iterations': 150, 'warmup': 20,
        'depth_shape': list(depth.shape), 'tolerance_mm': 6.0,
        'median_ms': {name: statistics.median(series) / 1e6 for name, series in timings.items()},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
