# Structure from Motion with GTSAM Bundle Adjustment

An incremental structure-from-motion (SfM) pipeline built step by step. It goes from raw photos to camera poses and a sparse 3D point cloud, then refines everything with bundle adjustment in GTSAM. I ran it on two datasets: a statue (**Buddha**) and an underwater shipwreck survey (**Tanit**).

Done for **EECE7150 Autonomous Field Robotics** at Northeastern University.

| Buddha (22 cameras, 1269 points) | Tanit (19 cameras, 4758 points) |
|---|---|
| ![Buddha point cloud after bundle adjustment](images/buddha_after_ba.png) | ![Tanit point cloud after bundle adjustment](images/tanit_after_ba.png) |

## Problem

Given an ordered set of photos from a moving camera, recover where each photo was taken (rotation and translation) and the 3D positions of the matched scene points. The core geometry (fundamental and essential matrices, pose recovery, triangulation) is implemented by hand. OpenCV is used only for feature detection, for PnP, and as a sanity check.

## Approach

**Part 1: Two-view geometry**
- SIFT features and ratio-test matching between neighbouring images.
- My own **normalized 8-point algorithm** for the fundamental matrix *F*, with rank-2 enforcement.
- My own **RANSAC** loop using the Sampson distance. I compared its inlier counts with OpenCV's `findFundamentalMat`.
- The essential matrix is *E = KᵀFK*, projected onto singular values (1, 1, 0). Neither dataset had a usable focal length in the EXIF data, so *K* uses an estimated focal length.
- I checked the results visually with epipolar lines.

![Epipolar lines on a Tanit image pair](images/tanit_epipolar_lines.png)

**Part 2: Triangulation and incremental reconstruction**
- I decomposed *E* into its four possible (R, t) solutions and kept the one that puts points in front of both cameras (cheirality check).
- Linear triangulation (Hartley & Zisserman §12.2).
- Each new image is registered with PnP against points that are already reconstructed, and its tracks are extended. Points are filtered by depth, reprojection error and ray angle.

**Part 3: Bundle adjustment in GTSAM**
- A factor graph with one `Pose3` per camera, one `Point3` per landmark and a `GenericProjectionFactorCal3_S2` per observation. Each factor uses a Huber robust noise model, and a prior on the first camera fixes the gauge.
- Optimized jointly with Levenberg–Marquardt.

## Results

| Dataset | Cameras | 3D points | Mean reprojection error (before → after BA) | Median (before → after BA) |
|---|---|---|---|---|
| Buddha | 22 | 1269 | 0.923 → 0.573 px | 0.658 → 0.463 px |
| Tanit (leg 2 of 3) | 19 | 4758 | 1.190 → 0.252 px | 0.866 → 0.159 px |

My RANSAC kept as many or more inliers than OpenCV's on every neighbouring pair I printed. For example, Buddha pair 0–1 kept 212 inliers to OpenCV's 185, with a 0.45 px mean Sampson error.

| Buddha reprojection error | Tanit reprojection error |
|---|---|
| ![Buddha error histogram](images/buddha_reproj_hist.png) | ![Tanit error histogram](images/tanit_reproj_hist.png) |

The `.ply` point clouds before and after bundle adjustment are in [`results/`](results/). You can open them in MeshLab or CloudCompare.

**Limitations:** the focal length is an estimate, not a calibration. The scale of the reconstruction is arbitrary, because the first baseline is set to 1. Scale drift can build up along the chain before bundle adjustment corrects it.

## How to run

1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put the images in place (see [data/README.md](data/README.md)):
   ```
   data/buddha/*.png
   data/tanit/*.tif
   tanit/galley.seq.rad      # image list that splits the Tanit survey into legs
   ```
3. Run `sfm_buddha.ipynb` or `sfm_tanit.ipynb`. In the Tanit notebook, `LEG` selects which survey leg to reconstruct.

Both notebooks were saved with their outputs, so you can read the results on GitHub without running them.

## Data

The images are **not** included in this repository. Both datasets were provided by the EECE7150 course staff. The Tanit images come from the deep-water survey of the Phoenician shipwreck *Tanit* described in [Ballard et al. (2002), *Iron Age Shipwrecks in Deep Water off Ashkelon, Israel*](https://www.jstor.org/stable/4126241). See [data/README.md](data/README.md).

## What I learned

- Implementing the 8-point algorithm by hand showed me why the details matter: point normalization keeps the linear system well conditioned, and rank-2 enforcement is what makes *F* a valid fundamental matrix.
- Two-view geometry only gives the translation *direction*. Keeping one consistent scale across many images needs shared 3D points. PnP against the existing points gives the full pose including scale, and it still works when neighbouring images are close together.
- Bundle adjustment helped most where the incremental chain had drifted the most. Tanit's mean error dropped almost 5×, compared with about 1.6× for Buddha.
- Small convention mistakes (world-to-camera vs camera-to-world, BGR vs RGB) are easy to make and hard to spot without plots at each step.
