# Adaptive Latent Decomposition for domain generalization in time series forecasting (ALD)


## Contents of this repository
* `Source code` and `datasets`.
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
- ald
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
git clone https://github.com/xxx/TSDG-ald
cd TSDG-ald
```
***
In the following examples, We use `DLinear` as the time series backbone and use the `stock_vol` dataset

### Generate random hyperparameter setups
```
python gen_random_hyperparam_settings.py stock_vol DLinear_ald 40
```

### Training
```
srun -p gpu --time=12:00:00 --gres=gpu:1  --mem=10G python train_main.py stock_vol DLinear_ald.csv DLinear_ald
```
* Run the above code 2 times to get results under 5 random seeds.

### Adaptive inference
```
srun -p gpu --time=12:00:00 --gres=gpu:1 --mem=10G python adapt_main.py stock_vol DLinear_ald.csv DLinear_ald repeat 0 '' sample
```
 
### Read results
```
python get_seed_results_adapt.py stock_vol DLinear_ald.csv DLinear_ald repeat 0 '' sample
```

## More Visualizations
### Sec 5.4.6 Decomposed latent variables analysis.
<!---[t-SNE visualization decomposed latent variables on different individual domains](https://github.com/user-attachments/files/20243530/fig8.pdf)-->
![image](https://github.com/user-attachments/assets/879d7a2f-c9f5-40be-8a4c-a117349c31e6)

### Sec 5.4.4 Probabilistic forecasting visualization
<!---[Forecasting visualizations on different datasets](https://github.com/user-attachments/files/20243541/fig9-12.pdf)-->
![fig9-12 (1)-1](https://github.com/user-attachments/assets/4d51085c-871a-4c3a-b0cc-df34f5280c69)

<!---
## Cite
Please cite our paper if you find this code useful for your research:

```

```
-->

