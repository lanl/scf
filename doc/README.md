# Use of SCF-Net

`src/main2.py` (2D) and `src/main3.py` (3D) train a network (default), validate a trained network on the validation set (`--check=<checkpoint>`), or apply it to an image or a volume (`--model=<checkpoint>`). One network detects faults from the image and the seismicity (`both`), from the image only (`image`), or from the seismicity only (`meq`). `python src/main2.py --help` lists all options.

## Data

All arrays are raw float32 files with the first (depth) axis fastest. The training and validation sets, as written by `2d/generate_data.py` and `3d/generate_data.py`, contain `<i>_img.bin` (seismic image) and `<i>_meq.bin` (seismicity location image) in `data_train` and `data_valid`, and `<i>_fsem.bin` (fault mask), `<i>_fdip.bin` (dip / 180), `<i>_fstrike.bin` (strike / 180, 3D only), and `<i>_fsem_meq.bin` (the faults that the seismicity indicates, the label of the seismicity-only mode) in `target_train` and `target_valid`. Without `<i>_fsem_meq.bin`, the label of the seismicity-only mode is the part of the faults within four samples of the seismicity.

The data generation runs on several MPI processes with `mpirun -np <n> python generate_data.py --mpi ...` (or `srun -n <n> ...`), with one or two OpenMP threads per process (`OMP_NUM_THREADS`). Every model depends only on its index and `--seed`, so the data do not depend on the number of processes.

The models have no faults, quasi-regular fault sets, thrust structures, flower-like branched fault systems, or random faults, with the shares `--p_none`, `--p_regular`, `--p_thrust` and `--p_flower` (the rest has random faults). Thrusts are mostly low-angle faults; the other faults dip 35 to 90 degrees. `--p_thrust=0` gives a high-dip-dominant data set, and `--p_regular=0 --p_flower=0 --p_thrust=0.95` a thrust-dominant one. `python generate_data.py --help` lists all options.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--n1`, `--n2`, `--n3` | 256 (2D), 128 (3D) | numbers of samples of the data, or of the input of inference |
| `--ntrain`, `--nvalid` | | numbers of training and validation samples |
| `--p_image`, `--p_meq` | `0.3`, `0.2` | shares of the training samples with the image only and with the seismicity only |
| `--crop1`, `--crop2`, `--crop3` | 128 (2D), 64 (3D) | smallest random training crop along every axis |
| `--crop_max` | sample size | largest random training crop along every axis, to fit the GPU memory |
| `--w_bce`, `--w_dip`, `--w_consist` | `1`, `1`, `1` | weights of the cross entropy of the fault probability (added to its Dice loss; a smaller weight gives fewer low-probability pixels), of the dip (and strike) loss, and of the patch-consistency loss (it needs `--w_bce` > 0) |
| `--epochs`, `--warmup`, `--lr`, `--bn_freeze` | `60`, `5`, `2e-4`, `6` | epochs, warmup epochs, learning rate, and final epochs with fixed batch-normalization statistics |
| `--gpus_per_node`, `--nodes`, `--precision` | `1`, `1`, `32` | GPUs per node, nodes, and precision of training (`bf16-mixed` needs GPUs with bfloat16, e.g., A100 or H100) |
| `--finetune`, `--resume` | | checkpoint that initializes the network, or from which the training resumes |
| `--mode` | `all` | inference from the `image` only, the seismicity only (`meq`), `both`, or `all` three |
| `--input`, `--input_meq`, `--input_events` | | image, seismicity location image, or event locations (a text or CSV file with the grid coordinates in its first columns); either input can be missing |
| `--b1`, `--b2`, `--b3`, `--p1`, `--p2`, `--p3` | whole image, 64 (2D), 32 (3D) | block sizes and overlaps of block-wise inference |
| `--scale` | `rms` | amplitude normalization of the image: `rms` of the whole image, or `agc` (local) |

With several GPUs, the training uses distributed data parallelism: the batch size is per GPU, and batch normalization uses the batches of all GPUs. Without SLURM, Lightning starts one process per GPU. With SLURM, start one task per GPU, also on one node, e.g., `srun --nodes=2 --ntasks-per-node=4 python src/main3.py --gpus_per_node=4 --nodes=2 ...`.

## Inference

For example, the faults of an image of 256 x 1024 samples from the image only, both inputs, and the seismicity only, block by block,

```
python src/main2.py --model=2d/result/last.ckpt --input=image.bin --input_meq=image.bin.meq \
    --n1=256 --n2=1024 --mode=all --b1=256 --b2=256 --p1=64 --p2=64 --output=predict
```

writes `predict.image.fsem`, `predict.both.fsem`, and `predict.meq.fsem` (fault probability) and the corresponding `.fdip` files (fault dip divided by 180 degrees where the fault probability exceeds `--fault_threshold`, 0.5 by default, zero elsewhere: the dip is learned on the true faults only, and a product with the probability would turn an uncertain sample into a wrong, smaller dip); in 3D, `src/main3.py` also writes `.fstrike` files, masked the same way. The image is normalized by its RMS once, the blocks start on the pooling grid of the network and are blended with a raised-cosine taper, and the image stays in the CPU memory while every block goes to the GPU, so a large volume gives the same faults as whole-volume inference.

## Fault surfaces

`src/fault_surfaces.py` (run by `run_surfaces.sh` on the field example) turns the outputs of an inference into discrete faults: polylines in 2D and triangulated surfaces in 3D. It thins the fault probability to fault cells along the predicted fault normal, links neighboring cells with similar orientations into faults, and merges pieces of a fault across gaps of up to `--max_gap` samples (Hale, 2013). Optimal surface voting (`--vote`; Wu and Fomel, 2018) suits a noisy fault probability. Run the inference with `--fault_threshold=0`, so that the dip and strike are written wherever cells may form. For example, in 3D,

```
python src/fault_surfaces.py --fsem=predict.image.fsem --fdip=predict.image.fdip --fstrike=predict.image.fstrike \
    --n1=128 --n2=256 --n3=256 --image=image.bin --color=dip --output=predict.image
```

writes `predict.image.faults.vtk` (the faults as VTK polydata with the attributes fault, probability, dip, and strike, for ParaView or pyvista), `.faults.txt` (the cells of the faults), `.faults.json` (a summary of every fault), `.faults` (the fault index on the grid), and `.faults.png` (the faults with the image, colored by `--color`). With `--h5`, it also writes `.faults.h5`, the faults in HDF5: the number of vertices `nvertex`, their coordinates `x1`, `x2`, `x3`, their attributes, and the number of triangles `ntriangle` and their vertices `triangles` (0-based indices; in 2D, the segments of the polylines). With `--events` (event locations, as given to the inference with `--input_events`; further columns, such as the magnitude, are attributes of the events) or `--meq` (whose maxima give the events), it writes `.events.vtk`, the events as balls colored by the first attribute. With `--volume`, it writes `.volume.vti`, the image, the seismicity location image, and the fault probability, dip, and strike as a VTK image. All VTK files share one frame, so ParaView displays them together: they place a sample (x1, x2, x3) at (X, Y, Z) = (x3, x2, -x1), or (0, x2, -x1) in 2D, so that x1 points down and x1, x2, x3 form a right-handed frame. The strike is the angle from x3 toward x2 (counterclockwise from X when seen from above). With the origins `--o1`, `--o2`, `--o3` and sampling intervals `--d1`, `--d2`, `--d3`, all outputs give the position o + d x of the sample x (the HDF5 files also keep the sampling in their attributes) and the dip and strike in that frame, which differ from those in samples when the intervals differ; all parameters stay in samples. The main controls are `--max_gap` (continuity), `--min_cells` (smallest fault), `--lower` and `--upper` (least probability of a cell, and of the most confident cell of a fault), `--smooth_surface` (radius of the local plane fits that smooth the faults, 4 samples), and `--max_hole` (largest hole in a 3D fault surface that is filled, 50 square samples).

With `--patches`, `src/fault_surfaces.py` also approximates every fault by planar patches with constant attributes, a second-step approximation that turns, for example, a surface that SCF-Net infers from many microseismic events into an ensemble of discrete fractures. It writes `.patches.vtk` (every patch as its triangles projected on its plane, or in 2D the straight segment that spans it, with the attributes fault, patch, probability, dip, strike, and area) and `.patches.txt` (every patch: its fault, number of triangles, area, center, dip, strike, mean probability, length along the strike, height along the dip, and the RMS angle and distance of the fault from its plane), and with `--h5` and `--image` also `.patches.h5` and `.patches.png`. Adjacent triangles merge into a patch as long as the RMS angle between the fault and the plane of the patch stays within `--patch_angle` (10 degrees) and the RMS distance within `--patch_distance` (1 sample). `--patch_size` (100 square samples) sets the smallest patch, and `--patch_length` (no limit by default) the largest extent of a patch, which splits large planar parts into an ensemble of smaller fractures. Parts of a fault too curved for the tolerances at the smallest size are dropped, and the run reports their share of the area.
