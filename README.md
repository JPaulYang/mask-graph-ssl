> ⚠️ This is an initial camera-ready release.  
> The current codebase focuses on structure and documentation;  
> a fully runnable version will be uploaded later.


### Python environment setup with Conda

```bash
conda create -n mask-graph python=3.10
conda activate mask-graph

pip3 install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/test/cu118
pip install torch_geometric
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.2.2%2Bcu118.html
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.2.2%2Bcu118.html
pip install torch-sparse -f https://data.pyg.org/whl/torch-2.2.2%2Bcu118.html
pip install torch-spline-conv -f https://data.pyg.org/whl/torch-2.2.2%2Bcu118.html
pip install rdkit-pypi
pip install pytorch-lightning yacs torchmetrics
pip install performer-pytorch
pip install tensorboardX
pip install ogb
pip install wandb

conda clean --all
```

### Dataset
Download the [chem_data](https://snap.stanford.edu/gnn-pretrain/data/chem_dataset.zip). The pre-training dataset is under `zinc_standard_agent`. Others are benchmarks, we mainly used: bace, bbbp, clintox, tox21, toxcast, muv, hiv, sider. Please delete other datasets at this point. Delete the `processed` dir in each dataset before pre-training and finetuning for the first time. Need to put a vocabulary for motifs `./vocab/motif_vocab.txt` before pretraining.

### Run the code
`cd` to the subdirectory for testing each backbone model.
For pretraining with GIN:
```bash
python pretrain_attrmask.py
```
For pre-training with GraphGPS:
```bash
python main.py --cfg ./configs/AttrMask.yaml
```
For finetuning:
```bash
python finetune.py
```

### Motif extraction
For each dataset, run `/GIN/motif_decompose.py` before training with MotifPred strategy. Motif vocabulary will be saved under `/${backbone}/dataset/${dataset_name}/vocab/`
### Analysis on Label distributions
Data collected by `./GIN/label_extraction_*.py`