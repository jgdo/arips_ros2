#!/usr/bin/env bash
# Install the Python dependencies and download the AI models used by object_grasping.
#
# Usage: src/arips_ros2/object_grasping/scripts/setup_models.sh [models_dir]
#   models_dir defaults to /home/rosuser/colcon_ws/models (outside git).
#
# - Python packages (torch CUDA 13.0, transformers, gdown, ...) are installed with uv into
#   /home/rosuser/colcon_ws/.venv (created with --system-site-packages on /usr/bin/python3.14).
#   Packages the system Python already provides (numpy, opencv, setuptools, pyyaml, ...) are
#   excluded so ROS tooling keeps its apt versions.
# - SAM3-LiteText (vil-uob/sam3-litetext-s0) is prefetched into the Hugging Face cache.
# - The GraspCNN state dict (Zainulabedin1/cornell-grasp-detection) is prefetched as well.
# - The RGB-only GR-ConvNet3 checkpoints released with Grasp-Anything (trained on Grasp-Anything,
#   Jacquard and Cornell) are downloaded from Google Drive to <models_dir>/grconvnet_rgb.
# - CCMP is cloned at a pinned commit into <models_dir>/ccmp. Its released checkpoint
#   best_test_miou.pth (5.2 GB, includes training state) is downloaded from Google Drive and
#   reduced to the encoder weights <models_dir>/ccmp/ccmp_encoder.pth. The DINOv3 layer files
#   that CCMP ships empty are filled from github.com/facebookresearch/dinov3.
#
# The script is idempotent: finished steps are skipped when re-run.
set -euo pipefail

SYSTEM_PYTHON=/usr/bin/python3.14
VENV_DIR=/home/rosuser/colcon_ws/.venv
PYTHON="$VENV_DIR/bin/python"
MODELS_DIR=${1:-/home/rosuser/colcon_ws/models}
CCMP_DIR="$MODELS_DIR/ccmp"
CCMP_REPO=https://github.com/shannany0606/CCMP.git
CCMP_COMMIT=15c388a93f1eacf3cb5d21ed549caf36b95606e4
DINOV3_COMMIT=6876159a11b4df116f30f667f8c9888617df0751
CCMP_DRIVE_FOLDER=https://drive.google.com/drive/folders/1DDFQ3e2N8zlXTvmt7n5K91hEdO_DKYen
SAM3_MODEL=vil-uob/sam3-litetext-s0
GRASP_CNN_MODEL=Zainulabedin1/cornell-grasp-detection
GRASP_CNN_REVISION=2244a04871ea83ed99566d5167c35e96f9670028
GRCONVNET_DIR="$MODELS_DIR/grconvnet_rgb"
# ICRA_2024_weights.zip of github.com/Fsoft-AIC/Grasp-Anything (RGB-only GR-ConvNet3)
GRCONVNET_DRIVE_ID=1OXVFXqv0rgxiVLz89tnSj0Xb-20ZJ4fH
GRCONVNET_DATASETS="grasp_anything jacquard cornell"

echo "== Python packages"
if [ ! -x "$PYTHON" ]; then
    uv venv --python "$SYSTEM_PYTHON" --system-site-packages --prompt colcon_ws "$VENV_DIR"
fi
EXCLUDES=$(mktemp)
trap 'rm -f "$EXCLUDES"' EXIT
"$SYSTEM_PYTHON" - "$EXCLUDES" <<'EOF'
import importlib.metadata as md
import re
import site
import sys

user_site = site.getusersitepackages()
allow_in_venv = {'colcon-core', 'protobuf'}
names = {'numpy', 'opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'onnxruntime'}
for dist in md.distributions():
    name = dist.metadata.get('Name') if dist.metadata else None
    if name and not str(getattr(dist, '_path', '')).startswith(user_site):
        norm = re.sub(r'[-_.]+', '-', name.lower())
        if norm not in allow_in_venv:
            names.add(norm)
open(sys.argv[1], 'w').write('\n'.join(sorted(names)) + '\n')
EOF
uv pip install --python "$PYTHON" \
    --torch-backend cu130 --excludes "$EXCLUDES" \
    torch torchvision "transformers>=5.6" kernels accelerate huggingface_hub gdown

echo "== SAM3-LiteText ($SAM3_MODEL)"
"$PYTHON" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$SAM3_MODEL'))"

echo "== GraspCNN ($GRASP_CNN_MODEL@$GRASP_CNN_REVISION, state dict only)"
"$PYTHON" -c "from huggingface_hub import hf_hub_download; \
print(hf_hub_download('$GRASP_CNN_MODEL', 'pytorch_model.bin', revision='$GRASP_CNN_REVISION'))"

echo "== GR-ConvNet RGB checkpoints ($GRCONVNET_DATASETS)"
mkdir -p "$GRCONVNET_DIR"
missing=0
for dataset in $GRCONVNET_DATASETS; do
    [ -f "$GRCONVNET_DIR/model_$dataset" ] || missing=1
done
if [ "$missing" = 1 ]; then
    ZIP="$GRCONVNET_DIR/ICRA_2024_weights.zip"
    "$PYTHON" -m gdown -O "$ZIP" "$GRCONVNET_DRIVE_ID"
    "$PYTHON" - "$ZIP" "$GRCONVNET_DIR" $GRCONVNET_DATASETS <<'EOF'
import os
import sys
import zipfile
zip_path, target, datasets = sys.argv[1], sys.argv[2], sys.argv[3:]
with zipfile.ZipFile(zip_path) as archive:
    for dataset in datasets:
        name = f'model_{dataset}'
        with open(os.path.join(target, name), 'wb') as out:
            out.write(archive.read(f'ICRA_2024_weights/{name}'))
EOF
    rm "$ZIP"
fi
ls -lh "$GRCONVNET_DIR"

echo "== CCMP code"
mkdir -p "$MODELS_DIR"
if [ ! -d "$CCMP_DIR/.git" ]; then
    git clone "$CCMP_REPO" "$CCMP_DIR"
fi
git -C "$CCMP_DIR" fetch --quiet origin
git -C "$CCMP_DIR" checkout --quiet "$CCMP_COMMIT"
# CCMP ships some of its DINOv3 layer files empty; take them from the DINOv3 repo.
DINOV3_RAW="https://raw.githubusercontent.com/facebookresearch/dinov3/$DINOV3_COMMIT/dinov3"
for name in utils:utils/utils patch_embed:layers/patch_embed rms_norm:layers/rms_norm \
        rope_position_encoding:layers/rope_position_encoding; do
    target="$CCMP_DIR/SegSwap/model/dinov3_layers/${name%%:*}.py"
    if [ ! -s "$target" ]; then
        curl -fsSL -o "$target" "$DINOV3_RAW/${name#*:}.py"
    fi
done

echo "== CCMP checkpoint"
if [ ! -f "$CCMP_DIR/ccmp_encoder.pth" ]; then
    if [ ! -f "$CCMP_DIR/best_test_miou.pth" ]; then
        # The folder also holds large annotation json files; only the checkpoint is needed.
        FILE_ID=$("$PYTHON" - "$CCMP_DRIVE_FOLDER" <<'EOF'
import sys
import gdown
files = gdown.download_folder(sys.argv[1], skip_download=True, quiet=True)
print(next(f.id for f in files if f.path.endswith('best_test_miou.pth')))
EOF
)
        (cd "$CCMP_DIR" && "$PYTHON" -m gdown --continue "$FILE_ID")
    fi
    "$PYTHON" - "$CCMP_DIR" <<'EOF'
import os
import sys
import torch
ccmp_dir = sys.argv[1]
checkpoint = torch.load(os.path.join(ccmp_dir, 'best_test_miou.pth'),
                        weights_only=False, map_location='cpu')
torch.save({'encoder': checkpoint['encoder']}, os.path.join(ccmp_dir, 'ccmp_encoder.pth'))
EOF
    rm "$CCMP_DIR/best_test_miou.pth"
fi
ls -lh "$CCMP_DIR/ccmp_encoder.pth"
echo "== done"
