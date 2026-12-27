# LiDAR Point-Cloud Motion Pipeline

A small Python package (Open3D + NumPy) with functions for the size, orientation, and rotation rate of an object in a sequence of time-of-flight point clouds.

- **On synthetic point clouds the functions work.** The tests build a 2 x 1 x 0.5 m box. Lined up with the axes, each side comes back within 0.05 m; a turned box reads too large. ICP finds a 5 degree turn within 1 degree when both clouds hold the same points.
- **On the ten real frames in this repository the results are wrong.** The code measures everything in view, not the object alone. The [next section](#what-is-wrong-on-the-sample-frames) says by how much.

It grew out of my algorithm work on a team project in a computer engineering design course (CE 315, Fort Lewis College, Fall 2024): point-cloud dimension and rotation-axis estimation, RPM estimation, and conversion of the vendor `.xbin` format.

## What is wrong on the sample frames

`python scripts/run_pipeline.py` prints these numbers for [`data/sample/`](data/sample/). None of them is a measurement of the test object.

| Output | Printed | Why it is wrong |
|---|---|---|
| Size | about 1.0 x 0.2 x 0.2 m; up to 0.49 m on the second axis | It is the box around every point in view, not around the object. The [drawing of the test rectangle](docs/dimensions_rectangle.png) says 10 x 4.5 x 1.5 cm, so the longest side is about 10 times too long |
| Motion | MOVING | Frames with different numbers of points always count as moving. Here every pair differs |
| Rotation rate | 0.95 deg/s (0.16 RPM) | ICP matches the whole scene, not the object. The script also assumes 1 s between frames; the file names are 2 to 78 s apart |
| Rotation axis | [-0.52, -0.84, 0.14] | It averages axes that point in unrelated directions |

- The orientation function has the same fault as the size: on these frames it returns the line through the separate clusters, not the object's long axis.
- The points are a whole scene: a narrow upright shape and several separate clusters over about 1 m.
- The first eight frames have 402 to 451 valid points out of 76,800. The last two, taken 78 s later, have 1,716 and 1,621, and only those two show a block on the upright shape. The first eight may not show the test object at all.
- Removing the invalid points does work on these frames.
- To measure the object, the frames would first have to be cropped to it, and the real frame times used. This repository does not do that.

## What it does

For a folder of `.pcd` frames, the pipeline reports:

1. **Size**: axis-aligned bounding-box extents of all points in a frame (`pcd_motion.dimensions`).
2. **Orientation**: unsigned principal axis from PCA (`pcd_motion.orientation`).
3. **Motion**: a mean-displacement test between frames that gates the ICP step (`pcd_motion.motion`).
4. **Rotation rate and axis**: point-to-point ICP between frame pairs, decomposed into axis/angle, averaged to deg/s and RPM (`pcd_motion.speed`). The script assumes 1 s between frames unless you pass `--dt`.

Ten sample frames (320 x 240 time-of-flight captures of the team's test rig) are in [`data/sample/`](data/sample/), so the pipeline runs without external data.

**Scope.** The 12 unit tests use synthetic point clouds. This package was put together after the course. It has never been checked against ground truth on real captures, and I claim no accuracy. In the course project the team also compared rotation rates with a motor turning at known speeds. Those results are not in this repository.

## Quick start

```bash
git clone https://github.com/Janga786/lidar-pointcloud-motion-pipeline.git
cd lidar-pointcloud-motion-pipeline

# Open3D needs these system libraries (Debian and Ubuntu names)
sudo apt-get install libegl1 libgl1 libgomp1 libidn2-0 libusb-1.0-0

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run on the ten sample frames
python scripts/run_pipeline.py
```

The driver prints the motion-detector result, the average rotation rate (deg/s and RPM), the mean rotation axis, and per-frame bounding-box extents.

---

## The pipeline, stage by stage

### 1. `preprocess.py` — load and clean

LiDAR captures contain spurious returns at infinity (no echo within
the sensor's range) and NaN values where the time-of-flight
electronics couldn't lock onto a phase.  Both wreck downstream
algorithms: PCA gets dominated by a single Inf and bounding boxes
blow up to infinite extent.
The loader strips these before any later stage sees them.

### 2. `dimensions.py` — bounding-box extents

The simplest possible "size" estimator: the axis-aligned bounding box
of the cloud.  One stray point anywhere in the frame is enough to
stretch it, so it only gives an object's size when the cloud holds
nothing else.  It is also sensitive to object
orientation (a rotated rectangle reads larger than its physical size
because the AABB has to grow to enclose the rotated extents).
Pair with `orientation.py` for orientation-invariant sizing.

### 3. `orientation.py` — PCA principal axis

The textbook PCA recipe applied to a 3 × *N* coordinate matrix:
subtract the centroid, form the 3 × 3 covariance matrix, run a
symmetric eigendecomposition (`np.linalg.eigh` is faster and more
numerically stable than `np.linalg.eig` because the covariance
matrix is guaranteed symmetric), and return the eigenvector with the
largest eigenvalue.  The result is the **unsigned** direction of
maximum variance — PCA cannot tell apart "long axis points +x" from
"long axis points −x".

### 4. `motion.py` — coarse motion gate

A cheap mean-displacement test between consecutive frames.  Used to
*gate* the expensive ICP computation in stage 5: if no motion is
detected, the pipeline reports the object as stationary and skips
the rotation analysis entirely.  The threshold is low (1 cm by
default), because a missed motion is worse than an extra ICP run.
The test compares point *k* with point *k*, and frames with different
numbers of points always count as moving.  On the sample frames that
is every pair, so the gate never closes and the ICP result is always
printed.

### 5. `speed.py` — ICP-based rotation rate

The headline algorithm.  Given two consecutive point clouds, 
point-to-point ICP recovers the SO(3) transform that aligns the second to the
first.  We decompose that transform into an axis/angle pair using

```math
\theta = \arccos\!\left(\frac{\mathrm{tr}\,R - 1}{2}\right),
\qquad
\hat n = \frac{1}{2 \sin \theta}
\bigl( R_{32} - R_{23},\; R_{13} - R_{31},\; R_{21} - R_{12} \bigr)
```

with safeguards at the degenerate angles (θ = 0 and θ = π).
Summed over the whole sequence, this produces the average rotation
rate in deg/s and a mean rotation axis.

For tumbling motion (axis itself rotating in the body frame), the
arithmetic mean of axes is no longer the right answer; the natural
generalisation is a Karcher mean on SO(3), which is left as an
extension exercise.

---

## Repository layout

```
lidar-pointcloud-motion-pipeline/
├── src/pcd_motion/             # the library (importable Python package)
│   ├── __init__.py             # public API
│   ├── preprocess.py           # 1. load + drop NaN/Inf
│   ├── dimensions.py           # 2. AABB extents
│   ├── orientation.py          # 3. PCA principal axis
│   ├── motion.py               # 4. frame-pair displacement test
│   └── speed.py                # 5. ICP rotation-rate estimation
│
├── scripts/
│   ├── run_pipeline.py         # end-to-end driver
│   └── xbin_to_pcd.py          # convert vendor `.xbin` → standard `.pcd`
│
├── data/sample/                # ten captured frames of the test rig
│
├── tests/
│   └── test_pcd_motion.py      # synthetic-cloud unit tests
│
├── docs/                       # drawings and test-plan table
│                               # (example_pointcloud.png and
│                               # dimensions_visualization.png show a
│                               # 1 x 1 x 1 cube, not a sample frame)
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Testing

```bash
pytest -q                # 12 synthetic-cloud unit tests
```

The tests use procedurally generated point clouds (no LiDAR
hardware required) to verify:

- AABB extents recover the synthesised box dimensions to within 0.05 units.
- PCA correctly identifies the long axis of a 5 × 0.1 × 0.1 stick.
- The motion detector flags translated clouds and clears static ones.
- The axis/angle decomposition round-trips through a known SO(3)
  rotation to floating-point precision.
- ICP recovers a 5° rotation about z to within 1°, when both clouds
  hold the same points and the matching distance is 0.5 m (the default
  is 2 cm).

## Test plan

The sample frames come from a rotating-target rig built for the course project. The team's parametric test plan (object shape, orientation, and 0, 1, and 5 RPM) is below; only the 10 frames in `data/sample/` are included in this repository, and nothing here records which test they belong to.

<p align="center">
<img src="docs/study_setup.png" alt="Parametric test plan table" width="60%"/>
</p>

## License

[MIT](LICENSE)
