# Resolution sensitivity and bidirectional feature routing for tiny object detection in aerial images

This release contains training recipes, a validation patch, model definitions, analysis scripts and per-seed results. E0 is the original YOLO11s detector, E1 adds the stride-4 branch, E2 changes the route between strides 4 and 8, E3 adds the Haar and exchange paths, and E4 adds shared semantic context with a dedicated optimizer. The file e7_body.py implements the E3 backbone. Model names in the tables take precedence over internal file names.

## Replay the reported analyses on a CPU

Run the following in the repository root with Python 3.12 in a fresh environment.

~~~bash
python -m pip install numpy pandas matplotlib==3.11.2
python analysis/build_paired_stats.py --data-dir data --require-final --out replay.json
python -c "import json; assert json.load(open('replay.json')) == json.load(open('data/current_stats.json'))"
python analysis/make_submission_figures.py --data-dir data --output-dir reproduced --require-final
~~~

The replay uses archived observations, without training. The 68 paired tests are grouped by split and contrast family. All mAP columns in the evaluation CSVs are fractions. Multiply by 100 before reporting percentage points. Compute contrasts before rounding. Tables 1 and 3 use current_multi_seed_eval.csv, Table 2 uses current_stats.json, Table 4 uses current_strict_size_recall.csv, Table 5 uses current_uavdt_eval.csv and Table 6 uses current_strict_efficiency.csv. YOLOv10s has identical plain and TTA entries at 1280 and no separate augmented estimate is reported. The diagnostics use a different matching protocol from mAP.

## Stage training and evaluation on Linux

The recorded runtime was Python 3.12.3, PyTorch 2.5.1+cu124 and Ultralytics 8.4.176 on an RTX 4080 SUPER. In a separate clean Linux environment with a compatible NVIDIA driver, install the matching build and stage a new, writable working directory. The helper copies the installed package and overlays the detection validator in the local copy. It rebases the original paths without editing this repository. Do not pre-create the destination. Use a path without spaces.

~~~bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install ultralytics==8.4.176 pandas matplotlib
python prepare_run.py "$HOME/aerial-run"
cd "$HOME/aerial-run"
export PYTHONPATH="$PWD/runtime:$PWD:$PWD/multi_seed"
python -c "import ultralytics; print(ultralytics.__version__, ultralytics.__file__)"
~~~

Verify the path is under aerial-run/runtime. Place the official yolo11s.pt, yolov8s.pt and yolov10s.pt initialization files in the run root. Check the YOLO11s SHA-256 against data/current_checkpoint_audit.json in the source repository. Training output directories must initially be empty. The 17 archived args.yaml files under code/runs are records only.

* [VisDrone](https://github.com/VisDrone/VisDrone-Dataset). Place VisDrone2019-DET-train, VisDrone2019-DET-val and VisDrone2019-DET-test-dev under datasets/VisDrone. Each split needs images/ and labels/ with matching stems. Use normalized YOLO boxes (class, center x, center y, width, height) in the ten-class order specified by VisDrone.yaml. Check 6471, 548 and 1610 images and 38759 validation boxes. Use the same converted data for every model.
* [UAVDT](https://sites.google.com/view/grli-uavdt/). Use datasets/UAVDT/uavdt/UAVDT_rz/{val,test}/{images,labels}. Match uavdt_frames.json exactly (271 and 272 resized frames). The evaluation reads normalized vehicle labels numbered 0 through 2, pooled into one class.
* Source imagery, converted annotations, original conversion scripts and model weights are not bundled. Obtain the benchmark data under their original terms. The exact prepared splits and checkpoint provenance should be checked with the corresponding author before claiming an identical GPU reproduction. The CPU replay does not need those inputs.

## Generate fresh runs after preparing the inputs

Run sequentially in the staged directory. In a fresh shell, restore PYTHONPATH as above. Use the dedicated scripts for E4. The base queue does not implement the second optimizer.

~~~bash
python -c "from train_queue import RUN_SPECS, train_spec; [train_spec(s) for s in RUN_SPECS if s.family != 'sgpca']"
python train_semantic_phase_context.py
python train_semantic_phase_context_seed.py --seed 1
python train_semantic_phase_context_seed.py --seed 2
python multi_seed/evaluate.py --visdrone-only
python multi_seed/uavdt_eval.py
python checkpoint_audit.py
python strict_diagnostics.py
python strict_efficiency.py
python strict_operator_profile.py
~~~

Review fresh outputs in results/ and runs/visdrone/. Keep them separate from the archived data. To repeat the statistics with new outputs, copy the matching CSVs to a fresh data directory, renaming multi_seed_uavdt_vehicle_only.csv to current_uavdt_eval.csv and prefixing each of the other CSV basenames with current_ as in the reference directory, then change --data-dir accordingly. Timings depend on hardware and software. No new training or inference has been performed to prepare this release.

## Integrity and notices

SHA256.json covers the files distributed here except itself. The historical checkpoint audit records the original training files. Comments in configuration files have been translated into English and staging changes absolute paths in a separate copy, so file hashes need not match their historical equivalents. See THIRD_PARTY_NOTICE.txt and licenses/ for the upstream validator.
