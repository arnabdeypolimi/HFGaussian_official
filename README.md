<div align="left">

# <b>HFGaussian</b>: Learning Generalizable Gaussian Human with Integrated Human Features

## Installation

Follow the step by step guide to run HFGaussian
```
conda env create --file environment.yml
conda activate hfgaussian
```
Then, compile the ```diff-gaussian-rasterization``` in [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) repository:
```
cd diff-gaussian-rasterization
pip install -e .
cd ..
```
(optinal) [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) provides a faster CUDA implementation of the correlation sampler to speed up the model without impacting performance:
```
git clone https://github.com/princeton-vl/RAFT-Stereo.git
cd RAFT-Stereo/sampler && python setup.py install && cd ../..
```
If compiled this CUDA implementation, set ```corr_implementation='reg_cuda'``` in [config/stereo_human_config.py](config/stereo_human_config.py#L33) else ```corr_implementation='reg'```.

## Run on synthetic human dataset

### Dataset Preparation
Code related to dataset generation can be found inside the `prepare_data` folder. 

- Use the `prepare_data/render_data` script to generate dataset using the THuman2.0 
- After rendering the images use `detectron2/projects/DensePose` to generate Densepose for each image. Use the original detectron2 GitHub code 


### Training


- Stage1: pretrain the depth prediction model. Set ```data_root``` in [stage1.yaml](config/stage1.yaml) to the path of unzipped folder ```render_data```.
```
python train_stage1.py
```

- Stage2: train the full model. Set ```data_root``` in [stage2.yaml](config/stage2.yaml) to the path of unzipped folder ```render_data```, and set the correct pretrained stage1 model path ```stage1_ckpt``` in [stage2.yaml](config/stage2.yaml)
```
python train_stage2.py
```


### Testing
- THuman2.0
  ```
  python test_eval.py
  ```
- THuman4.0
  ```
  python test_eval_th4.py
  ```

- Real-world data:  
```
python test_real_data.py \
--test_data_root 'PATH/TO/REAL_DATA' \
--ckpt_path 'PATH/TO/stage2_final.pth' \
--src_view 0 1 \
--ratio=0.5
```

- Freeview rendering: run the following code to interpolate freeview between source views, and modify the ```novel_view_nums``` to set a specific number of novel viewpoints.
```
python test_view_interp.py \
--test_data_root 'PATH/TO/RENDER_DATA/val' \
--ckpt_path 'PATH/TO/stage2_final.pth' \
--novel_view_nums 5
```


