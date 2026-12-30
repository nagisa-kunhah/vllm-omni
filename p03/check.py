"""Validate the local copy and count expert assignments on decode steps only."""
from pathlib import Path
import json
import numpy as np

data = Path(__file__).parent / "results"
for b in (1, 2, 4, 8, 16):
    timing = json.loads((data/f"timing-B{b}.json").read_text())
    assert [r["tokens"] for r in timing] == [1,32]*4
    assert all(r["lengths"] == [r["tokens"]]*b for r in timing)
    samples = [(timing[i+1]["seconds"]-timing[i]["seconds"])*1000/31 for i in (2,4,6)]
    profile = json.loads((data/f"profile-B{b}.json").read_text())
    assert profile["files"] and all((data / Path(f).relative_to("/workspace/results")).is_file() for f in profile["files"])
    routes = []
    for i in range(b):
        with np.load(data/f"routes/B{b}-request{i}.npz") as r:
            assert list(r["generated"]) == profile["ids"][i]
            ids = r["experts"]
            assert ids.shape == (len(r["prompt"])+7,40,8), ids.shape
            routes.append(ids[-7:])
    ids = np.stack(routes, axis=2).reshape(7,40,b*8)
    assert ids.min()>=0 and ids.max()<256
    counts = np.apply_along_axis(np.bincount,2,ids,minlength=256)
    assert np.all(counts.sum(axis=2)==b*8)
    np.save(data/f"counts-B{b}.npy",counts)
    print(b, "ms/step",np.median(samples),samples,"active experts", (counts>0).sum(axis=2).mean(),"max load",counts.max())
