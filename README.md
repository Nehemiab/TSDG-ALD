# Latti
LAtent decomposiTion wiTh adaptIve inference for time series forecasting (Latti)


## Contents of this repository
* Source code and datasets.
* Pipelines about how to run and get results.


## Prerequisites
The code has been successfully tested in the following environment:
* Python 3.9.19
* PyTorch 2.4.0
* CUDA 11.8
* Numpy 1.24.1
* Pandas 2.2.1

## Folder structure
```sh
- latti
    - algorithms/ # model python files
	- data/ # dataset folders
		- kaggle_favorita
		- stock
		- ..
    - experiments/ # store experiment settings and results
    - lib/ # evaluation files, etc
    - data.py # data loader file
    - train_main.py
    - ... (other python files)
```
## Getting Started
### Prepare your code
Clone this repo:
```bash
git clone https://github.com/xxx/TSDG-latti
cd TSDG-latti
```
***
In the following examples, We use `DLinear` as the time series backbone and use the `stock_vol` dataset

### Generate random hyperparameter setups
```
python gen_random_hyperparam_settings.py stock_vol DLinear_latti 40
```

### Training
```
srun -p gpu --time=12:00:00 --gres=gpu:1  --mem=10G python train_main.py stock_vol DLinear_latti.csv DLinear_latti
```
* Run the above code 2 times to get results under 5 random seeds.

### Adaptive inference
```
srun -p gpu --time=12:00:00 --gres=gpu:1 --mem=10G python adapt_main.py stock_vol DLinear_latti.csv DLinear_latti repeat 0 '' sample
```
 
### Read results
```
python get_seed_results_adapt.py stock_vol DLinear_latti.csv DLinear_latti repeat 0 '' sample
```

<!---
## Cite
Please cite our paper if you find this code useful for your research:

```

```
-->

