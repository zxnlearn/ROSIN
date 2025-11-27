<h1 align="center">  Relighting Scenes with Object Insertions in Neural Radiance Fields</h1>

<div align="center">
    <p>
        <a >Xuening Zhu</a><sup>1</sup>&nbsp;&nbsp;
        <a href="[https://renjiaoyi.github.io/]">Renjiao Yi</a><sup>1†</sup>&nbsp;&nbsp;
        <a >Xin Wen</a><sup>12</sup>&nbsp;&nbsp;
        <a href="[http://www.zhuchenyang.net/]">Chenyang Zhu</a><sup>1</sup>&nbsp;&nbsp;
        <a href="[https://kevinkaixu.net/]">Kai Xu</a><sup>2</sup>
    </p>
    <p>
        <sup>1</sup>College of Computer Science and Technology, National University of Defense Technology &nbsp;&nbsp;
        <sup>2</sup>Xiangjiang Laboratory &nbsp;&nbsp;
    </p>
    <p>
        <sup>†</sup> Corresponding Author
    </p>
</div>

<p align="center">
    <a href="https://ieeexplore.ieee.org/document/10856249" target="_blank">
    <img src="https://img.shields.io/badge/Paper-00AEEF?style=plastic&logo=arxiv&logoColor=white" alt="Paper">
    </a>
</p>
<div align="center">
  <img src="./assets/teaser.jpg" width="90%">
</div>



## ✨ Overview
This repository contains the official implementation of the paper: "Relighting Scenes with Object Insertions in Neural Radiance Fields".

We presents a novel pipeline for seamlessly integrating objects into scenes using Neural Radiance Fields (NeRFs), enabling realistic relighting and physical interactions like shadow casting. Our method employs a hybrid lighting representation combining Spherical Harmonics and Spherical Gaussians to handle both high- and low-frequency lighting components effectively.
## 🚀 Quick Start

### 1. Clone & Install Dependencies
First, clone the repository and install the required packages.
```bash
git clone https://github.com/zxnlearn/ROSIN.git
cd ROSIN

conda create --name ROSIN python=3.9
conda activate ROSIN

# Prepare pip.
conda install pip
pip install --upgrade pip

# Install requirements.
pip install -r requirements.txt

# Manually install rmbrualla's `pycolmap` (don't use pip's! It's different).
git clone https://github.com/rmbrualla/pycolmap.git ./internal/pycolmap
```
### 2\. Datasets
The datasets are sourced from mipnerf-360 and NeRF.
Put datasets under ./DATA_input
### 3\. Training
Train the bonsai and lego datasets separately:
- **bonsai dataset**: LLFF type (`Config.dataset_loader`)
- **lego dataset**: Blender type (`Config.dataset_loader = 'blender'`)

**Important Note**: During training, ensure `ModelConfig.merge` is set to `False`, otherwise training will fail.

```bash
# Train bonsai dataset
python train.py --gin_configs=configs/bonsai.gin

# Train lego dataset  
python train.py --gin_configs=configs/lego.gin
```


### Object Insertion and Relighting

#### Prerequisite
Set `ModelConfig.merge = True` in the scene configuration for object insertion.

#### 1. Object Insertion into Scene
```bash
python mergerenderraw.py --gin_configs=configs/bonsai.gin --gin_bindings="Config.render_path = True" --logtostderr
```
#### 2. Object Insertion with Point Light Relighting:
First, generate shadow maps. The provided example keeps the scene and object static while moving the point light source,
then perform relighting.
```bash
python mergerendershadowmap.py --gin_configs=configs/bonsai.gin --gin_bindings="Config.render_path = True" --logtostderr
python mergerendershadow.py --gin_configs=configs/bonsai.gin --gin_bindings="Config.render_path = True" --logtostderr
```
#### 2. Object Insertion with HDR Relighting:
This example demonstrates HDR relighting with viewpoint movement while keeping the scene and object static.

**Important Note**: The shadow map generation and relighting processes must correspond to the light pose calculation to obtain correct results. 
If the results are not ideal, it may be due to issues with the relative position between the HDR environment map and the scene. 
You can adjust the light pose calculation process in `mergerenderhdrshadowmap.py`.

```bash
python mergerenderhdrshadowmap.py --gin_configs=configs/bonsai.gin --gin_bindings="Config.render_path = True" --logtostderr
python mergerenderhdr.py --gin_configs=configs/bonsai.gin --gin_bindings="Config.render_path = True" --logtostderr
```



## Acknowledgements

Our work builds upon a fantastic open-source project. We'd like to express our gratitude to the authors of:

* [mipnerf-360](https://github.com/google-research/multinerf.git)
* [mipnerf-360](https://github.com/google-research/multinerf.git)


## 📜 Citation

If you find our work useful, please consider citing:

```bibtex
@ARTICLE{10856249,
  author={Zhu, Xuening and Yi, Renjiao and Wen, Xin and Zhu, Chenyang and Xu, Kai},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={Relighting Scenes With Object Insertions in Neural Radiance Fields}, 
  year={2025},
  volume={35},
  number={7},
  pages={6787-6802},
  keywords={Lighting;Neural radiance field;Rendering (computer graphics);Shadow mapping;Three-dimensional displays;Light sources;Pipelines;Image reconstruction;Geometry;Image color analysis;Relighting;object insertion;intrinsic decomposition},
  doi={10.1109/TCSVT.2025.3535599}}

```

