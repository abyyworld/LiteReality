"""How many training photos see each splat of a served bundle (room + bodies at the corrected
physics poses, door shut: where the splats were when the photos were taken), by
`contrib.seen_counts` (in the frame, in front, not hidden behind the photo's dense depth). Cached
as ~/LiteReality-scans/fix_round/seen_<tag>.npz (counts in the served order of `common.served`).

    uv run --frozen python results/fix_round/seen.py live poseopt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"
BUNDLES = {"live": C.LIVE, "poseopt": C.RUNS / "q_pose_opt_sh3_cut"}


def path(tag: str) -> Path:
    return CACHE / f"seen_{tag}.npz"


def load(tag: str) -> np.ndarray:
    return np.load(path(tag))["trained"]


def main(tags):
    cams = R.training_cameras()
    for tag in tags:
        if path(tag).is_file():
            print(tag, "cached")
            continue
        s, labels, names, _ = C.served(BUNDLES[tag])
        trained = R.seen_counts(s.positions, cams, trained_only=True)
        np.savez_compressed(path(tag), trained=trained, labels=labels, names=np.array(names))
        print(tag, "saved", {n: float(np.median(trained[labels == k])) for k, n in enumerate(names)})


if __name__ == "__main__":
    main(sys.argv[1:] or ["live"])
