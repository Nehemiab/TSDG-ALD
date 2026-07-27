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
srun -p gpu --time=36:00:00 --gres=gpu:1  --mem=10G python train_main.py stock_vol DLinear.csv DLinear
srun -p gpu --time=36:00:00 --gres=gpu:1  --mem=10G python train_main.py stock_vol DLinear_ald.csv DLinear_ald

'''

try:
    dataset_name = sys.argv[1]
    setting_file = sys.argv[2]
    algorithm = sys.argv[3]
except:
    print ('Usage: python train_main.py <dataset_name> <setting_file> <algorithm>')
    exit()

print(f'dataset_name:{dataset_name}, setting_file:{setting_file}, algorithm:{algorithm}')


cuda_available = torch.cuda.is_available()
print(f'cuda:{cuda_available}')
cuda = 0

early_stopping_patience = 10
scaling = not dataset_name.startswith(('xjtu', 'v8'))
epochs = int(os.environ.get("ALD_EPOCHS", "150"))

os.makedirs("experiments", exist_ok=True) 
experiment_dir = 'experiments/'+dataset_name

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

# d_emb = np.array([])
max_seed = 0 # check if we should train under more seeds or stop 

while table[table['in_progress'] == -1].isnull()['score'].sum() > 0:
    idx = table[table['in_progress'] == -1].isnull()['score'].idxmax()
    algorithm = table.loc[idx, 'algorithm']
    is_ald_algorithm = algorithm.endswith(('ald')) or algorithm.startswith('Chronos_ald')
    learning_rate = table.loc[idx, 'learning_rate']
    batch_size = int(table.loc[idx, 'batch_size'])
    d_hidden = int(table.loc[idx, 'd_hidden'])

    seq_len = dim_inputseqlen + dim_outputseqlen # not used
    pred_len = dim_outputseqlen  

    if not algorithm.startswith(('deepar','DLinear','autoformer','FEDformer','Chronos')) and algorithm not in ['adarnn','vrnn']:
        kernel_size = int(table.loc[idx, 'kernel_size'])

    if algorithm.startswith(('DLinear','autoformer','FEDformer')):
        seq_len = dim_inputseqlen
        pred_len = dim_outputseqlen
        moving_avg = int(table.loc[idx, 'moving_avg'])

    if algorithm.endswith('cedar'):
        gamma = float(table.loc[idx, 'gamma'])
        loss_dis = str(table.loc[idx, 'loss_dis'])
        reg = str(table.loc[idx, 'reg'])
 
    pretrain_epochs = epochs
    if algorithm.endswith('fish'):
        meta_lr = float(table.loc[idx, 'meta_lr'])
        pretrain_epochs = 20

    if is_ald_algorithm:
        beta = float(table.loc[idx, 'beta'])
        alpha = float(table.loc[idx, 'alpha'])
        seq_len = dim_inputseqlen
        moving_avg = int(table.loc[idx, 'moving_avg'])


    N = int(table.loc[idx, 'N'])
    dropout = table.loc[idx, 'dropout']
    seed = int(table.loc[idx, 'seed'])
    fix_seed(seed)

    max_seed = seed
    if cuda_available:
        device = torch.device("cuda:{}".format(cuda))
        table.loc[idx, 'in_progress'] = cuda
    else:
        device = torch.device("cpu")
        table.loc[idx, 'in_progress'] = 99

    table.to_csv(file_experiments, sep=';', index=False) # mark in_progress
    

    # Training loop
    print('---- Hyperparameter setting ----')
 
    filename = f"{experiment_dir}/{algorithm}/{algorithm}_seed{seed}_hid{d_hidden}_lr{learning_rate}_bs{batch_size}_dp{dropout}_N{N}"
    os.makedirs(f"{experiment_dir}/{algorithm}", exist_ok=True) 

    if not algorithm.startswith(('deepar','DLinear','autoformer','FEDformer','Chronos')) and algorithm not in ['adarnn','vrnn']:
        filename += f"_knl{kernel_size}"

    if algorithm.startswith(('DLinear','autoformer','FEDformer')):
        filename += f"_ma{moving_avg}"

    if algorithm.endswith('cedar'):
        filename += f"_gm{gamma}_ld{loss_dis}_rg{reg}"
 
    if algorithm.endswith('fish'):
        filename += f"_mlr{meta_lr}"

    if is_ald_algorithm or algorithm.endswith(('cvae')):
        if algorithm.startswith('autoformer'):
            filename += f"_beta{beta}_al{alpha}"
        else:
            filename += f"_ma{moving_avg}_beta{beta}_al{alpha}"

    print(f'filename:{filename}')
    
    
    # init data
    if algorithm.endswith('oracle'):
        dataset = timeseries_dataset_standard(dataset_name, dim_inputseqlen, dim_outputseqlen, seed=seed, train_ratio=0.8)
    else:
        dataset = timeseries_dataset(dataset_name, dim_inputseqlen, dim_outputseqlen, seed=seed, train_ratio=0.8)
    training_set = dataset.load('train')
    validation_set = dataset.load('validate')
    test_set = dataset.load('test')
    num_domains = training_set.num_doms
    # Initialize sample sets
    id_samples_train = torch.randperm(len(training_set))
    id_samples_validate = torch.randperm(len(validation_set)) 
    id_samples_test = torch.randperm(len(test_set)) 
    print(f'num_samples_train:{len(training_set)}')
    print(f'num_samples_validate:{len(validation_set)}')
    print(f'num_samples_test:{len(test_set)}')


    n_batch_train = (len(id_samples_train) + batch_size - 1) // batch_size 
    n_batch_validate = (len(id_samples_validate) + batch_size - 1) // batch_size
    print(f'# batch_train:{n_batch_train}, #batch_validate:{n_batch_validate}')

    if 'model' in locals(): del model
    params = eval(table.loc[idx, 'params_train'])
    print('params=',params)
    fix_seed(seed)
    model = instantiate_model(algorithm)(*params).to(device) 
    print(model) 
    print('#Params:{}'.format(count_parameters(model))) 

    start_training = time.time()
    optimizer = optim.Adam(model.parameters(), lr = learning_rate)
 
 
    '''
    pretrain
    '''
    loss_train = np.zeros((pretrain_epochs))
    loss_validate = np.zeros((pretrain_epochs))
    loss_validate_best = 1e12
    early_stopping_counter = 0
    best_epoch = 0
    if is_ald_algorithm and '_e2e_' not in algorithm:
        for epoch in range(pretrain_epochs):
            print(f'Pretrain Epoch {epoch + 1}/{pretrain_epochs}')
            model, loss_train[epoch], _, _, _, _ = loop_latent_pretrain(model, training_set, optimizer, batch_size, id_samples_train, train=True, metrics=True, scaling=scaling)    
            _, loss_validate[epoch], _, _, _, _ = loop_latent_pretrain(model, validation_set, optimizer, batch_size, id_samples_validate, train=False, metrics=True, scaling=scaling)    
            if epoch == 0:
                torch.save({'epoch':epoch, 
                        'model_state_dict':model.state_dict(),
                        'optimizer_state_dict':optimizer.state_dict()}, filename)
            if loss_validate[epoch] < loss_validate_best:
                torch.save({'epoch':epoch, 
                        'model_state_dict':model.state_dict(),
                        'optimizer_state_dict':optimizer.state_dict()}, filename)
                loss_validate_best = loss_validate[epoch]
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1
            if (early_stopping_counter == early_stopping_patience) | (epoch == pretrain_epochs - 1):
                loss_train = loss_train / n_batch_train
                loss_validate = loss_validate / n_batch_validate
                break
                
        print('---- Pre-Training Done ----\n')
        checkpoint = torch.load(filename, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

    elif algorithm.endswith('fish'):
        for epoch in range(pretrain_epochs):
            print(f'Pretrain Epoch {epoch + 1}/{pretrain_epochs}')
            model, _, _, _, _, _ = loop_fixed_window(model, training_set, optimizer, batch_size, id_samples_train, train=True, metrics=True)    

    loss_train = np.zeros((epochs))
    loss_validate = np.zeros((epochs))
    loss_validate_best = 1e20
    early_stopping_counter = 0
    best_epoch = 0
    if algorithm == 'adarnn':
        weight_mat, dist_mat = None, None
    if algorithm.endswith('groupdro'):
        q = None
    for epoch in range(epochs):
        print(f'Epoch {epoch + 1}/{epochs}')

        if algorithm.endswith('fish'):
            model = loop_fish(model, training_set, optimizer, batch_size, id_samples_train, train=True, metrics=True, meta_lr=meta_lr, params=params)    
            _, loss_validate[epoch], yhat_tot, y_tot, x_tot, df_validate = loop_fixed_window(model, validation_set, optimizer, batch_size, id_samples_validate, train=False)    
        else:
            model, loss_train[epoch], _, _, _, _ = loop_fixed_window(model, training_set, optimizer, batch_size, id_samples_train, train=True)    
            _, loss_validate[epoch], yhat_tot, y_tot, x_tot, df_validate = loop_fixed_window(model, validation_set, optimizer, batch_size, id_samples_validate, train=False)    

        if epoch == 0:
            torch.save({'epoch':epoch, 
                    'model_state_dict':model.state_dict(),
                    'optimizer_state_dict':optimizer.state_dict()}, filename)
        if loss_validate[epoch] < loss_validate_best:
            torch.save({'epoch':epoch, 
                    'model_state_dict':model.state_dict(),
                    'optimizer_state_dict':optimizer.state_dict()}, filename)
            df_validate.to_csv(filename + '_validate.csv')
            loss_validate_best = loss_validate[epoch]
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
        if (early_stopping_counter == early_stopping_patience) | (epoch == epochs - 1):
            loss_train = loss_train / n_batch_train
            loss_validate = loss_validate / n_batch_validate
            df_loss = pd.DataFrame({'Validation_loss':loss_validate,'Training_loss':loss_train})
            df_loss.to_csv(filename + '_loss.csv')
            break
    end_training = time.time()
    print(f'Training time: {end_training-start_training:.5f}s')
    table = read_table(file_experiments)
    table.loc[idx, 'score'] = loss_validate_best / n_batch_validate
    table.to_csv(file_experiments, sep=';', index=False)

    print('---- Training Done ----\n')

    # Test 
    checkpoint = torch.load(filename, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    optimizer=None
    _, loss_test, yhat_tot, y_tot, x_tot, df_test = loop_fixed_window(model, test_set, optimizer, batch_size, id_samples_test, train=False)

    df_test.to_csv(filename + '_test.csv')
    n_batch_test = (len(id_samples_test) + batch_size - 1) // batch_size
    table.loc[idx, 'test_score'] = loss_test / n_batch_test
    table.loc[idx, 'in_progress'] = -1
    table.to_csv(file_experiments, sep=';', index=False)
    print('---- Testing Done ----\n')
    print(f'filename:{filename} \n')


print('Training and testing completed')
print(datetime.datetime.now())
 
if max_seed == 0:
    # Get the best parameters and create new settings
    table = read_table(file_experiments)
    check_train = table['score'].isnull().sum() == 0
    check_test =  table['test_score'].isnull().sum() == 0
    print(f"check_train {check_train}, check_test {check_test}")
    if check_train and check_test:
        idx = table[table['score'] != 0]['score'].idxmin()
        print('best_params',table.loc[idx])
        for i in range(1,5):
            new_row = table.loc[idx].copy()
            new_row['seed'] = i
            new_row['score'] = ''
            new_row['test_score'] = ''
            table.loc[len(table.index)] = new_row.values
        table.to_csv(file_experiments, sep=';', index=False)
        print('Please retrain it for new settings...')
    else:
        print('!!! Something wrong/only partial settings were trained !!!')
