# InfoCons: Identifying Interpretable Critical Concepts In Point Clouds via Information Theory

This is the official implementation of **"InfoCons: Identifying Interpretable Critical Concepts In Point Clouds via Information Theory"**, accepted at **ICML 2025**.


<details>
  <summary><strong>📒 Abstract: InfoCons – an information-theoretic framework for decomposing point clouds into 3D concepts</strong></summary>

>  Interpretability of point cloud (PC) models becomes imperative given their deployment in safety-critical scenarios such as autonomous vehicles. We focus on attributing PC model outputs to interpretable critical concepts, defined as meaningful subsets of the input point cloud. To enable human-understandable diagnostics of model failures, an ideal critical subset should be *faithful* (preserving points that causally influence predictions) and *conceptually coherent* (forming semantically meaningful structures that align with human perception). We propose InfoCons, an explanation framework that applies information-theoretic principles to decompose the point cloud into 3D concepts, enabling the examination of their causal effect on model predictions with learnable priors. We evaluate InfoCons on synthetic datasets for classification, comparing it qualitatively and quantitatively with four baselines. We further demonstrate its scalability and flexibility on two real-world datasets and in two applications that utilize critical scores of PC. 
</details>

![](./images/github.png)

## 🚀 Installation

### 1. Clone the repository and set up the environment
```sh
git clone https://github.com/llffff/infocons-pc.git
cd infocons-pc

conda create -n infocons python=3.11 -y
conda activate infocons
```

### 2. Set environment variables

- Make sure the CUDA path is correctly set. Replace xxx with your actual CUDA version:
```sh
export CUDA_HOME=/usr/local/cuda-xxx 
export PATH=${CUDA_HOME}/bin:$PATH
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:$LD_LIBRARY_PATH
```

- Check consistency:
```sh
echo $PATH
echo $LD_LIBRARY_PATH
echo $CUDA_HOME
nvcc -V 
```
>✅ We recommend GCC 9+:

```sh
gcc -v 
${CUDA_HOME}/bin/nvcc --list-gpu-arch  # Useful for debugging build errors
```

### 3. Install dependencies

```sh
# Match PyTorch to your CUDA version
pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 # your cude version
pip install -U torchtext torchdata

pip install nltk protobuf==3.20.0
pip install opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
pip install ninja scikit-learn matplotlib seaborn tensorboardX
pip install plotly==5.18.0 nbformat kaleido
pip install wandb multimethod gdown termcolor pyvista
pip install h5py plyfile
```

### 4. Compile CUDA-dependent modules

```sh
cd code
pip install ./pointnet2_ops_lib/ 
pip install torch_scatter
pip install einops
```

## 🔥 Quick Start

### Step 1: Train or Load a Classifier (e.g., DGCNN)
You can either train your own classifier or use our pretrained DGCNN.

#### Option A: Train DGCNN from scratch
```sh
git clone https://github.com/antao97/dgcnn.pytorch.git
cd dgcnn.pytorch

# Download ModelNet40 dataset
wget https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
unzip modelnet40_ply_hdf5_2048.zip
mv modelnet40_ply_hdf5_2048 data/

# Train a DGCNN classifier
python main_cls.py --dataset modelnet40 --exp_name cls_1024 --num_points 1024 --k 20
```

#### Option B: Use our pretrained model

Make sure you’ve also downloaded the dataset (as above), then run:
```sh
cd code
python test_dgcnn.py
# Output: Overall Acc: 92.30%
python test_curvenet.py
# Overall Acc: 93.40%
```
### Step 2: Run Visualization with Learned Weights and Priors

We provide pretrained weights and priors under the checkpoints/ directory. You can run visualization directly:

```sh
cd code
python vis.py \
  --model DGCNN \
  --pretrained_path checkpoints/dgcnn_best_model.pth \
  --dataset ModelNet40 \
  --split test \
  --prior_path checkpoints/gaussian_prior/prior_dgcnn.pth  \
  --category flower_pot --behavior all \
  --output_dir vis_results_dgcnn \
  --config config/infocons-dgcnn.yaml
```

- Critical points (200pts):
![](./images/flower_pot.png)

- Hierarchical concepts:
![](./images/bench_hierarchy.png)

```sh
cd code
python vis.py \
  --model curvenet \
  --pretrained_path checkpoints/curvenet_best_model.t7 \
  --dataset ModelNet40 \
  --split test \
  --prior_path checkpoints/gaussian_prior/prior_curvenet.pth  \
  --category flower_pot --behavior all \
  --output_dir vis_results_curvenet \
  --config config/infocons-curvenet.yaml
```

- Critical points (200pts):
![](./images/curvenet_desk.png)

- Hierarchical concepts:
![](./images/curvenet_bench_hierarchy.png)

## 🙏 Acknowledgement

We thank the authors of open-sourced point cloud models, including [DGCNN](https://github.com/antao97/dgcnn.pytorch), [CurveNet](https://github.com/tiangexiang/CurveNet), and others, whose implementations greatly facilitated our development.