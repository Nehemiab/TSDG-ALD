import time, os, sys
import datetime
import torch
import torch.optim as optim
import pandas as pd
import numpy as np
from lib.utils import * 
from lib.train_loop import *
from data import *
torch.backends.cudnn.benchmark = False
num_cores = 2
torch.set_num_threads(2)

'''
e.g., 
srun -p gpu --time=36:00:00 --gres=gpu:1 --mem=10G python adapt_main.py stock_vol DLinear_ald.csv DLinear_ald repeat '' sample

'''

try:
    dataset_name = sys.argv[1]
    setting_file = sys.argv[2]
    algorithm = sys.argv[3]
    adapt_method = str(sys.argv[4])
    adapt_part = str(sys.argv[5])
    adapt_type = str(sys.argv[6])

except:
    print ('Usage: python train_main.py <dataset_name> <setting_file> <algorithm> <adapt_method> <adapt_part `empty/decoder+z/decoder`> <adapt_type sample/domain/batch#>')
    exit()

print(f'dataset_name:{dataset_name}, setting_file:{setting_file}, algorithm:{algorithm}')


cuda_available = torch.cuda.is_available()
print(f'cuda:{cuda_available}')
cuda = 0

scaling = True

os.makedirs("experiments", exist_ok=True) 
experiment_dir = 'experiments/'+dataset_name
os.makedirs(f"{experiment_dir}/{algorithm}", exist_ok=True) 

if dataset_name.startswith(('xjtu', 'v8')):
    dim_inputseqlen = 32
    dim_outputseqlen = 10
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2
elif dataset_name.startswith(('favorita','stock')):
    dim_inputseqlen = 60
    dim_outputseqlen = 14
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2
elif dataset_name in ['traffic']:
    dim_inputseqlen = 28
    dim_outputseqlen = 7
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2
elif dataset_name == 'power':
    dim_inputseqlen = 24*5 #6*12
    dim_outputseqlen = 24 #6*3
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2  
elif dataset_name in ['web','web_plat']:
    dim_inputseqlen = 90
    dim_outputseqlen = 30
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2  
elif dataset_name == 'exchange':
    dim_inputseqlen = 120
    dim_outputseqlen = 30
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2 
else:
    dim_inputseqlen = 30
    dim_outputseqlen = 7
    dim_maxseqlen = dim_inputseqlen + dim_outputseqlen * 2 

print(f"dim_inputseqlen:{dim_inputseqlen}, dim_outputseqlen:{dim_outputseqlen}")
file_experiments = experiment_dir + f'/{setting_file}'
print(file_experiments)
table = read_table(file_experiments)
# print(table)


df = pd.read_csv(file_experiments,sep=';')
# print(df)
best_param = df[df['seed']==2]
print('best_param', best_param)
learning_rate = best_param['learning_rate'].values[0]
d_hidden = int(best_param['d_hidden'].values[0])
batch_size = int(best_param['batch_size'].values[0])
dropout = best_param['dropout'].values[0]
N = int(best_param['N'].values[0])

if not algorithm.startswith(('deepar','ar','DLinear','gpt','autoformer')) and algorithm not in ['adarnn','vrnn','unitime']:
    kernel_size = int(best_param['kernel_size'].values[0])

if algorithm.startswith(('DLinear','autoformer')):
    moving_avg = int(best_param['moving_avg'].values[0])


if algorithm.endswith(('cvae','ald')):
    beta = float(best_param['beta'].values[0])
    alpha = float(best_param['alpha'].values[0])
    moving_avg = int(best_param['moving_avg'].values[0])

seq_len = dim_inputseqlen 
pred_len = dim_outputseqlen  

if cuda_available:
    device = torch.device("cuda:{}".format(cuda))
else:
    device = torch.device("cpu")


 
best_adapt_lr = learning_rate * 0.1
print(f'No validation, and we are using the lr = {best_adapt_lr} (best_adapt_lr = learning_rate * 0.1)')
print('---- Start testing ... ----\n')

seed_i = 0
while seed_i < 5:
    filename = f"{experiment_dir}/{algorithm}/{algorithm}_seed{seed_i}_hid{d_hidden}_lr{learning_rate}_bs{batch_size}_dp{dropout}_N{N}"

    if not algorithm.startswith(('deepar','DLinear','autoformer')) and algorithm not in ['adarnn','vrnn']:
        filename += f"_knl{kernel_size}"

    if algorithm.startswith(('DLinear','autoformer')):
        filename += f"_ma{moving_avg}"

    if algorithm.endswith(('cvae','ald')):
        if algorithm.startswith('autoformer'):
            filename += f"_beta{beta}_al{alpha}"
        else:
            filename += f"_ma{moving_avg}_beta{beta}_al{alpha}"

 
    # init data
    dataset = timeseries_dataset(dataset_name, dim_inputseqlen, dim_outputseqlen, seed=seed_i, train_ratio=0.8)
    training_set = dataset.load('train')
    validation_set = dataset.load('validate')
    test_set = dataset.load('test')
    num_domains = training_set.num_doms
    id_samples_validate = torch.randperm(len(validation_set))  
    id_samples_test = torch.randperm(len(test_set))
    print(f'num_samples_validate:{len(validation_set)}')
    print(f'num_samples_test:{len(test_set)}')

 
    if 'model' in locals(): del model
    params = eval(table.loc[0, 'params_train'])
    print('params=',params)
    fix_seed(seed_i)
    model = instantiate_model(algorithm)(*params).to(device) 
    # print(model) 
    print('#Params:{}'.format(count_parameters(model))) 

    # Test 
    checkpoint = torch.load(filename, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    best_weight_decay = 1e-5

    optimizer = optim.Adam(model.parameters(), lr = best_adapt_lr, weight_decay=best_weight_decay)
    _, loss_test, yhat_tot, y_tot, x_tot, df_test = loop_fixed_window_adapt(model, test_set, optimizer, batch_size, id_samples_test, train=False, adapt=True, padding=adapt_method, adapt_part=adapt_part,adapt_type=adapt_type)
    
    res_filename = filename + f'_{adapt_method}_{adapt_part}_{adapt_type}_test.csv'
    df_test.to_csv(res_filename)
    n_batch_test = (len(id_samples_test) + batch_size - 1) // batch_size
    seed_i += 1
print('---- Testing Done ----\n')
print(f'res_filename:{res_filename} \n')
print(f" The best adapt lr is {best_adapt_lr}, weight_decay is {best_weight_decay}")


print('Testing completed')
print(datetime.datetime.now())
 
