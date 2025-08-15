import numpy as np
import sys
import random
import pandas as pd
import os

'''
e.g., 
python gen_random_hyperparam_settings.py stock_vol DLinear 40
python gen_random_hyperparam_settings.py stock_vol DLinear_ald 40
'''

try:
    dataset_name = sys.argv[1]
    algorithm = sys.argv[2]
    n_config = int(sys.argv[3])
except:
    print ('Usage: python gen_hyperparam_search.py <dataset_name> <algorithm> <n_config>')
    exit()

print(f'dataset_name:{dataset_name}, algorithm:{algorithm}, n_config:{n_config}')



def generate_random_configurations(hyperparameters, num_configs=20):
    configurations = []
    generated_configs = set()
    
    while len(configurations) < num_configs:
        config = {}
        for param, values in hyperparameters.items():
            config[param] = random.choice(values)
        
        config_tuple = tuple(sorted(config.items()))
        if config_tuple not in generated_configs:
            configurations.append(config)
            generated_configs.add(config_tuple)
    
    return configurations
 

def max_num_combination(d):
        len_list = [len(v) for k,v in d.items()]

        def multiplyList(myList):
            result = 1
            for x in myList:
                result = result * x
            return result
        return multiplyList(len_list)

hyperparameters = {
    'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
    'd_hidden': [32, 64],
    'dropout': [0.3],
    'N': [3, 5],
    'batch_size': [64]
}

if algorithm.startswith('last'):
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len]"

elif algorithm.startswith('deepar'):
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N]"

    if algorithm.endswith('fish'):
        hyperparameters_new = {
            'meta_lr': [0.0005, 0.005, 0.05],
        }
        hyperparameters.update(hyperparameters_new)
    elif algorithm.endswith('cedar'): 
        hyperparameters_new = {
            'gamma': [1.0, 1e-2, 1e-4, 1e-6, 1e-8],
            'loss_dis': ['abs','sqaure'],
            'reg': ['ddd']
        }
        hyperparameters.update(hyperparameters_new)
        test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, gamma, loss_dis, reg]"
        training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, gamma, loss_dis, reg]"

    elif algorithm.endswith('ald'): 
        hyperparameters_new = {
            'moving_avg': [5],  # not used, adaptively selected
            'beta': [10.0, 5.0, 1.0],
            'alpha': [1.0] # not used, dynamically learned
        }
        hyperparameters.update(hyperparameters_new)
        test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, moving_avg, beta, alpha, num_domains]"
        training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, moving_avg, beta, alpha, num_domains]"
    
elif algorithm.startswith('wavenet'):
    hyperparameters_new = {
        'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
        'kernel_size': [5, 9, 13],
    }
    hyperparameters.update(hyperparameters_new)
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, kernel_size]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, kernel_size]"

    if algorithm.endswith('fish'):
        hyperparameters_new = {
            'meta_lr': [0.0005, 0.005, 0.05],
        }
        hyperparameters.update(hyperparameters_new)
    elif algorithm.endswith('cedar'): 
        hyperparameters_new = {
            'gamma': [1.0, 1e-2, 1e-4, 1e-6, 1e-8],
            'loss_dis': ['abs','sqaure'],
            'reg': ['ddd']
        }
        hyperparameters.update(hyperparameters_new)
        test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, kernel_size, gamma, loss_dis, reg]"
        training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, kernel_size, gamma, loss_dis, reg]"
    elif algorithm.endswith('ald'): 
        hyperparameters_new = {
            'moving_avg': [5],  # not used, adaptively selected
            'beta': [10.0, 5.0, 1.0],
            'alpha': [1.0] # not used, dynamically learned
        }
        hyperparameters.update(hyperparameters_new)
        test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, kernel_size, seq_len, moving_avg, beta, alpha, num_domains]"
        training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, kernel_size, seq_len, moving_avg, beta, alpha, num_domains]"
elif algorithm == 'timellm':
    hyperparameters_new = {
        'batch_size':[32],
        'N': [3],
        'patch_size':[4, 6, 8],
        'stride':[2, 4]
    }
    hyperparameters.update(hyperparameters_new)
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, patch_size, stride, prompt_domain]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, patch_size, stride, prompt_domain]"
    
elif algorithm.startswith('DLinear'):
    hyperparameters_new = {
        'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
        'd_hidden': [32],  # not used
        'N': [3], # not used
        'moving_avg': [5, 9, 13, 17]
    }
    hyperparameters.update(hyperparameters_new)
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg]"
    if algorithm.endswith('fish'):
        hyperparameters_new = {
            'meta_lr': [0.0005, 0.005, 0.05],
        }
        hyperparameters.update(hyperparameters_new)
    elif algorithm.endswith(('ald')): 
        hyperparameters_new = {
            'd_hidden': [32, 64],  
            'moving_avg': [5],  # not used, adaptively selected
            'beta': [10.0, 5.0, 1.0],
            'alpha': [1.0] # not used, dynamically learned
        }
        hyperparameters.update(hyperparameters_new)
        test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg, beta, alpha, num_domains]"
        training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg, beta, alpha, num_domains]"
    
elif algorithm.startswith(('gpt','unitime')):
    hyperparameters_new = {
        'N': [3, 6],
        'patch_size':[4, 6, 8],
        'stride':[2, 4, 6]
    }
    hyperparameters.update(hyperparameters_new)
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, patch_size, stride]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, patch_size, stride]"


elif algorithm.startswith(('autoformer','FEDformer')):
    hyperparameters_new = {
        'd_hidden': [32, 64],
        'N': [3],
        'moving_avg': [5, 9, 13, 17]
    }
    hyperparameters.update(hyperparameters_new)
    test_params = "[test_set.d_lag, test_set.d_cov, test_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg]"
    training_params = "[training_set.d_lag, training_set.d_cov, training_set.dim_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg]"
 
n_config = min(n_config, max_num_combination(hyperparameters))
configurations_set = generate_random_configurations(hyperparameters, n_config)
hyperparameters_names = list(configurations_set[0].keys())
config_df = pd.DataFrame(columns=['algorithm','seed']+hyperparameters_names+['score','in_progress','test_score','params_test','params_train'])

for i in range(len(configurations_set)):
    config_df.loc[i] = [algorithm, 0] + list(configurations_set[i].values()) + ['',-1,''] + [test_params,training_params]
    

print(config_df,len(config_df))
os.makedirs('experiments', exist_ok=True) 
folder = f'experiments/{dataset_name}'
filename = f'{algorithm}.csv'
os.makedirs(folder, exist_ok=True) 
config_df.to_csv(f'{folder}/{filename}',sep=';', index=False)
print(f'Hyperparameter search file is generated: {folder}/{filename}')
