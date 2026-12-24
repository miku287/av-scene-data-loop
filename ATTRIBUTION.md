# Attribution

The 3 base images, labels and calibration files under `data/raw/kitti_base/` are sample files from the KITTI object-detection data, obtained from:

- Repository: <https://github.com/kuixu/kitti_object_vis>
- Path: `data/object/training/{image_2,label_2,calib}`
- Original KITTI benchmark: <https://www.cvlibs.net/datasets/kitti/>

The local demo expands those 3 samples into 72 augmented records (horizontal flips, lighting changes, weather overlays and optional quality degradation). It does **not** redistribute the full KITTI dataset. KITTI data is intended for non-commercial research use; check the original benchmark terms before redistributing the sample files.
