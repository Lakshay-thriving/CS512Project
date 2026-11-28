# Run the trained models

The repository includes the project's source code, aggregate results and plots, report and slides, two selected model weights, and the final resumable checkpoints. The weights and checkpoints use Git LFS, so run `git lfs pull` after cloning. The baseline and Mamba weights are about 251 MB and 137 MB; the resumable checkpoints are separate files of similar size.

The [EchoNet-Dynamic dataset](https://echonet.github.io/dynamic/) must be obtained by each user from Stanford. Its research use agreement does not permit publishing the videos, labels, or tracings here. The authors' EchoNet implementation is also obtained separately from [echonet/dynamic](https://github.com/echonet/dynamic) for training and paired evaluation. The single-video demo below only needs the source in this repository and the two saved weights.

## Local inference

Use Python 3.10. Set up an environment from the project root:

```bash
git lfs pull
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pass a 112 x 112 EchoNet-style AVI video that you are allowed to use. This prints the baseline and Mamba EF estimates for the complete clip and a clip with 25% random missing frames. It also saves an annotated preview and replayable video locally:

```bash
python scripts/demo_mamba_video.py \
  --video /path/to/video.avi --data /path/to/your/EchoNet-Dynamic \
  --device cpu --missing 25 --pattern random \
  --output outputs/demo_mamba/demo.png \
  --video-output outputs/demo_mamba/demo.m4v
```

The script accepts `--device mps` or `--device cuda` where available. If `--data` has no `FileList.csv`, it still runs, but does not print the dataset EF label. Its saved preview and video contain frames from the input video, so keep those local under the dataset agreement.

## Container inference

With Docker installed, build after `git lfs pull`:

```bash
docker build -t team9-ef .
mkdir -p demo-output
docker run --rm \
  -v "/absolute/path/to/approved/videos:/data:ro" \
  -v "$PWD/demo-output:/results" \
  team9-ef --video /data/example.avi --data /data \
  --device cpu --missing 25 --pattern random \
  --output /results/demo.png --video-output /results/demo.m4v
```

On Linux, the demo writes an `.avi` annotated video because macOS `avconvert` is unavailable. The path printed by the script is the actual output. Do not publish the resulting preview or video if they show EchoNet-Dynamic frames.

## Resume training or reproduce the evaluation

`echonet_ef_full/best.pt` and `outputs/mamba_full/best.pt` are the selected inference weights. `echonet_ef_full/checkpoint.pt` and `outputs/mamba_full/latest.pt` preserve the final training states for reference or resumption. The Mamba training script resumes from `latest.pt` when it is in its `--output` directory. The baseline's original training flow uses its `checkpoint.pt` in the output directory. See [README.md](README.md) for the training and paired TEST commands.

The published plots and tables are under `outputs/`. Per-video predictions, masks, sample frames, and videos are intentionally not part of the public package because they contain dataset identifiers or imagery. Short smoke-test checkpoints are also omitted; they are not the models used for the reported results.
