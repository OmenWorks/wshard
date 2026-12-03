# wshard (Python)

Python reader, writer, CLI, and robotics ecosystem bridges for the **W-SHARD** (v0.1 & Robotics v0.2) binary episode format.

One `.wshard` file (`role=0x05`) holds a cryptographically sealed episode: short-GOP keyframe-indexed video (`ContentTypeVideo` + `WVID`), asynchronous multi-rate sensors (`ep.align()`), subtask/language spans (`event/*`), actions, rewards, and world-model `omen/*` / `uncert/*` / `residual/*` lanes. Derived passes attach as zero-duplication `meta/overlay` shards, and datasets bundle into 64-byte-aligned `.wpack` archives (`role=0x09`) for 2-RTT HTTP 206 Range-GET access.

```python
from wshard import save_wshard, load_wshard
from wshard.types import Episode, Channel, DType
import numpy as np

ep = Episode(id="ep_001", length=100)
ep.env_id = "CartPole-v1"
ep.observations["state"] = Channel(
    name="state", dtype=DType.FLOAT32, shape=[4],
    data=np.random.randn(100, 4).astype(np.float32),
)
ep.actions["ctrl"] = Channel(
    name="ctrl", dtype=DType.INT32, shape=[1],
    data=np.zeros((100, 1), dtype=np.int32),
)
ep.rewards = Channel(
    name="reward", dtype=DType.FLOAT32,
    shape=[], data=np.ones(100, dtype=np.float32),
)

save_wshard(ep, "episode.wshard")
loaded = load_wshard("episode.wshard")
```

See the [project README](https://github.com/phenomenon0/wshard) for the
format specification, the cross-language story, and benchmarks.

## Install

```bash
pip install "git+https://github.com/phenomenon0/wshard.git#subdirectory=py"
```

## Optional extras

`wshard` is not on PyPI yet, so extras go on the git URL:

```bash
GIT="git+https://github.com/phenomenon0/wshard.git#subdirectory=py"

pip install "wshard[robotics] @ $GIT" # video (av+pillow), hdf5, mcap, bf16
pip install "wshard[video] @ $GIT"    # PyAV + Pillow for H.264/AV1/MJPEG blocks
pip install "wshard[hdf5] @ $GIT"     # h5py for ALOHA/robomimic HDF5 bridge
pip install "wshard[mcap] @ $GIT"     # mcap for ROS2/MCAP multi-rate bridge
pip install "wshard[bf16] @ $GIT"     # ml_dtypes for bfloat16 channels
pip install "wshard[torch] @ $GIT"    # PyTorch / LeRobot adapter
pip install "wshard[dev] @ $GIT"      # pytest, build tools
```

## Status

Beta. Looking for external users to test it against real robot/RL/world-model
pipelines. Bug reports welcome at https://github.com/phenomenon0/wshard/issues.

## License

Apache-2.0.
