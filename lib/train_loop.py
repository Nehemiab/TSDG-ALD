import torch
import time
import numpy as np
import torch.utils.data as torchdata
import torch.nn.functional as F
from torch.distributions import Normal
import torch.optim as optim
from itertools import cycle
import torch.autograd as autograd
torch.autograd.set_detect_anomaly(True)
from lib.utils import calc_metrics, fish_step, calc_point_metrics
import copy, random

'''
for real data check data_min and data_max
'''
""" Loop to calculate output of one epoch"""

def loop_basic(model, data, optimizer, batch_size, id_samples, train, metrics=True, scaling=True):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    num_forecasts = len(quantiles)
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    
    yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop
    start = time.time()
    # print(len(data_generator))
    for i, (X, Y) in enumerate(data_generator):
        # if not train and i ==len(data_generator)-1:
        #     break
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        # print(X.shape,Y.shape)
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])
        Y = Y[-dim_outputseqlen:]
        # print(X.shape, Y.shape)
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()            
        # Create lags and covariate tensors
        if scaling:
            scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
            X[:, :, -dim_lag:] /= scaleY
            Y /= scaleY[:,[-1]]
        else:
            scaleY = torch.tensor([1.0])
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        X_cov = X[:, :, :dim_cov]
        X_lag = X[:window, :, -dim_lag:]
 
        X_cov, X_lag, Y = X_cov.to(device), X_lag.to(device), Y.to(device)
        scaleY = scaleY.to(device)
        if train:
            optimizer.zero_grad()
            mean, variance = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(mean, variance) 
            loss_batch = -distr.log_prob(Y).mean()
            loss_batch.backward()
            optimizer.step()
        else:                        
            with torch.no_grad():
                mean_prev = X_lag[dim_inputseqlen, :, [-1]].clone().detach()
                for t in range(dim_outputseqlen):
                    X_lag[dim_inputseqlen + t, :, [-1]] = mean_prev
                    mean, variance = model(X_cov, X_lag[:dim_inputseqlen+t+1], t + 1, Y, domain)
                    mean_prev = mean[-1].clone().detach().clamp(data_min, data_max)
                distr = Normal(mean, variance) 
                loss_batch = -distr.log_prob(Y).mean()
        # predicted_mean = mean
        # Append loss, calculate quantiles
        loss += loss_batch.item()
        yhat = distr.sample([n_samples_dist])
        yhat *= scaleY
        yhat_q = torch.quantile(yhat, quantiles, dim=0)
        yhat_tot[:, :, i*batch_size:j, :] = yhat_q.detach().cpu().numpy()
        
    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    yhat_tot = np.clip(yhat_tot, data_min, data_max)


    if metrics:
        output = 0
        y, yhat = y_tot[:, :, output], yhat_tot[:, :, :, output]
        df = calc_metrics(yhat, y, quantiles.cpu().numpy())
            
    return model, loss, yhat_tot, y_tot, x_tot, df

 
def loop_fixed_window(model, data, optimizer, batch_size, id_samples, train, metrics=True, scaling=True,generated_data=None):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    num_forecasts = len(quantiles)
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop
    start = time.time()
    for i, (X, Y) in enumerate(data_generator):
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])

        Y = Y[-dim_outputseqlen:]
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()            
        # Create lags and covariate tensors
        if scaling:
            scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
            X[:, :, -dim_lag:] /= scaleY
            Y /= scaleY[:,[-1]]
        else:
            scaleY = torch.tensor([1.0])
        
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        # X_emb = X[:, :, :dim_emb].long()
        X_cov = X[:, :, :dim_cov]
        X_lag = X[:dim_inputseqlen, :, -dim_lag:]
 
        X_cov, X_lag, Y, domain = X_cov.to(device), X_lag.to(device), Y.to(device), domain.to(device)
        scaleY = scaleY.to(device)
        if train:
            optimizer.zero_grad()
            mean, variance, add_loss = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(mean, variance)
            if getattr(model, "use_token_loss", False):
                loss_batch = add_loss
            else:
                loss_batch = -distr.log_prob(Y).mean()
                if add_loss:
                    loss_batch += add_loss
            loss_batch.backward()
            optimizer.step()
        else:                        
            with torch.no_grad():
                mean, variance, _ = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
                distr = Normal(mean, variance) 
                loss_batch = -distr.log_prob(Y).mean()

        # Append loss, calculate quantiles
        loss += loss_batch.item()
        yhat = distr.sample([n_samples_dist])
        yhat *= scaleY
        yhat_q = torch.quantile(yhat, quantiles, dim=0)
        yhat_tot[:, :, i*batch_size:j, :] = yhat_q.detach().cpu().numpy()
        
    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    yhat_tot = np.clip(yhat_tot, data_min, data_max)

    if metrics:
        output = 0
        y, yhat = y_tot[:, :, output], yhat_tot[:, :, :, output]
        df = calc_metrics(yhat, y, quantiles.cpu().numpy())
            
    return model, loss, yhat_tot, y_tot, x_tot, df


def pad_time_feat(X_cov, pad_len, remain_len):
    # X_cov: seq_len, batch_size(=1), dim_feat
    first_element = X_cov[0] 
    match_mask = torch.all(X_cov == first_element, dim=-1)  # Compare across feature dimension
    # print(match_mask.shape,'=====')
    # Find the positions where the mask is True
    match_positions = torch.nonzero(match_mask).squeeze()
    # print('match_positions',match_positions, len(match_positions))
    if len(match_positions.size()) < 2:
        v = torch.flip(X_cov[pad_len],dims=[0])
        # print(v.shape,'==++==',X_cov.shape)
        return torch.cat((torch.flip(X_cov[:pad_len],dims=[0]), X_cov[:remain_len]),dim=0)

    match_positions = match_positions[:,0]
    # elif len(match_positions.size()) == 4:
    # print('match_positions22222',match_positions)

    # We want the second match, so return the second position
    if len(match_positions) >= 2:
        position = match_positions[-1]  # Second match position
        return torch.cat((X_cov[position-pad_len:position], X_cov[:remain_len]),dim=0)
    else:
        return None  # No second match found
    
def loop_fixed_window_adapt(model, data, optimizer, batch_size, id_samples, train, metrics=True, scaling=True, adapt=True, padding='zero',adapt_part='',adapt_type='sample'):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    num_forecasts = len(quantiles)
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop

    original_state = model.state_dict()

    start = time.time()
    for i, (X, Y) in enumerate(data_generator):
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])

        Y = Y[-dim_outputseqlen:]
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()            
        # Create lags and covariate tensors
        if scaling:
            scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
            X[:, :, -dim_lag:] /= scaleY
            Y /= scaleY[:,[-1]]
        else:
            scaleY = torch.tensor([1.0])
        
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        # X_emb = X[:, :, :dim_emb].long()
        X_cov = X[:, :, :dim_cov]
        X_lag = X[:dim_inputseqlen, :, -dim_lag:]
 
        X_cov, X_lag, Y, domain = X_cov.to(device), X_lag.to(device), Y.to(device), domain.to(device)
        scaleY = scaleY.to(device)
        if train:
            optimizer.zero_grad()
            mean, variance, add_loss = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(mean, variance) 
            loss_batch = -distr.log_prob(Y).mean()
            if add_loss:
                loss_batch += add_loss
            loss_batch.backward()
            optimizer.step()
        else: 
            if adapt and adapt_type == 'sample':
                original_state = model.state_dict()
                # pretrained_params = {name: param.clone().detach() for name, param in original_state.items()}

                loss_batch = 0
                # model = copymodel  # Start with a copy of the original model
                model.train()
                mean_batch, variance_batch = [], []
                for batch_idx in range(X_cov.size(1)):  # Iterate over individual samples in the batch
                    # Extract single sample
                    X_cov_sample = X_cov[:, batch_idx:batch_idx + 1, :]
                    X_lag_sample = X_lag[:, batch_idx:batch_idx + 1, :]
                    Y_sample = Y[:, batch_idx:batch_idx + 1, :]
                    domain_sample = domain[batch_idx:batch_idx + 1]
                    Y_sample_train = X_lag_sample[-dim_outputseqlen:]  

                    # print(X_cov_sample.shape,'X_cov_sample')
                    X_cov_sample_train = pad_time_feat(X_cov_sample, dim_outputseqlen, dim_inputseqlen)

                    if padding == 'zero':
                        # padding within the model
                        input_padding = torch.zeros_like(X_lag_sample[:dim_outputseqlen]).to(device)
                        # print(input_padding.shape, 'input_padding')
                        pass
                    elif padding == 'mean':
                        mean_value = X_lag_sample[: dim_inputseqlen - dim_outputseqlen].mean(dim=0)  # Mean across seq_len for each batch and feature
                        input_padding = mean_value.unsqueeze(0).expand(dim_outputseqlen, -1, -1)  # Expand to match the shape
                        # print(input_padding.shape, 'input_padding')
                        # print(input_padding)
                    elif padding == 'repeat': #
                        repeated = X_lag_sample[:dim_outputseqlen]
                        noise_scale = repeated.std() / 2  # Scale noise based on the mirrored part's standard deviation
                        noise = torch.randn_like(repeated) * noise_scale 
                        input_padding = (repeated + noise).to(device)
                    elif padding == 'rm': # reverse_mirror
                        # mirrored = torch.flip(
                        #                     X_lag_sample[dim_inputseqlen - dim_outputseqlen : dim_inputseqlen], dims=[0]
                        #                 ).to(device)
                        # Mirror padding works by reflecting the sequence around its edge. Since you are adding padding to the beginning, reflecting the first few points creates a smooth transition that mimics the behavior of the original sequence.
                        mirrored = torch.flip(
                                            X_lag_sample[:dim_outputseqlen], dims=[0]
                                        ).to(device)
                        # print(mirrored.std())
                        noise_scale = mirrored.std() / 2  # Scale noise based on the mirrored part's standard deviation
                        noise = torch.randn_like(mirrored) * noise_scale 
                        input_padding = (mirrored + noise).to(device)
                
                    # Fine-tune model on the single sample
                    for ii in range(1):
                        optimizer.zero_grad()
                        
                        if padding == 'zero':
                            mean, variance, add_loss = model(
                                X_cov_sample[: dim_inputseqlen - dim_outputseqlen], X_lag_sample[: dim_inputseqlen - dim_outputseqlen], dim_outputseqlen, Y_sample_train, domain_sample, adapt_part, padding
                            )
                        else:
                            X_lag_sample_train = torch.cat(
                                (input_padding, X_lag_sample[: dim_inputseqlen - dim_outputseqlen]), dim=0
                            )
                            mean, variance, add_loss = model(
                                X_cov_sample_train, X_lag_sample_train, dim_outputseqlen, Y_sample_train, domain_sample, adapt_part
                            )

                        distr = Normal(mean, variance)
                        loss_sample = -distr.log_prob(Y_sample_train).mean()
                        if add_loss:
                            loss_sample += add_loss
                        # print(f"loss_sample={loss_sample}  proximal_loss={proximal_loss}")

                        loss_sample.backward()
                        optimizer.step()

                    # Test the fine-tuned model on the single sample
                    with torch.no_grad():
                        mean, variance, _ = model(
                            X_cov_sample,
                            X_lag_sample,
                            dim_outputseqlen,
                            Y_sample,
                            domain_sample
                        )
                        distr = Normal(mean, variance)
                        test_loss_sample = -distr.log_prob(Y_sample).mean()

                    # print(f"Sample {batch_idx} test loss: {test_loss_sample.item()}")
                    loss_batch = loss_batch + test_loss_sample

                    mean_batch.append(mean)
                    variance_batch.append(variance)
                    
                    model.load_state_dict(original_state)

                # Convert mean_batch and variance_batch to tensors
                mean_batch = torch.cat(mean_batch, dim=1)  # Shape: [output_seq_len, batch_size, feature_dim]
                variance_batch = torch.cat(variance_batch, dim=1)  # Shape: [output_seq_len, batch_size, feature_dim]
                distr = Normal(mean_batch, variance_batch)
                loss_batch = loss_batch / X_cov.size(1)
            elif adapt and adapt_type == 'sample-online':
                loss_batch = 0
                # model = copymodel  # Start with a copy of the original model
                model.train()
                mean_batch, variance_batch = [], []
                for batch_idx in range(X_cov.size(1)):  # Iterate over individual samples in the batch
                    # Extract single sample
                    X_cov_sample = X_cov[:, batch_idx:batch_idx + 1, :]
                    X_lag_sample = X_lag[:, batch_idx:batch_idx + 1, :]
                    Y_sample = Y[:, batch_idx:batch_idx + 1, :]
                    domain_sample = domain[batch_idx:batch_idx + 1]

                    # print(X_cov_sample.shape,'X_cov_sample')
                    X_cov_sample_train = pad_time_feat(X_cov_sample, dim_outputseqlen, dim_inputseqlen)
                    if padding == 'zero':
                        input_padding = torch.zeros_like(X_lag_sample[:dim_outputseqlen]).to(device)
                        # print(input_padding.shape, 'input_padding')
                    elif padding == 'mean':
                        mean_value = X_lag_sample[: dim_inputseqlen - dim_outputseqlen].mean(dim=0)  # Mean across seq_len for each batch and feature
                        input_padding = mean_value.unsqueeze(0).expand(dim_outputseqlen, -1, -1)  # Expand to match the shape
                        # print(input_padding.shape, 'input_padding')
                        # print(input_padding)
                    elif padding == 'repeat': #
                        repeated = X_lag_sample[:dim_outputseqlen]
                        noise_scale = repeated.std() / 2  # Scale noise based on the mirrored part's standard deviation
                        noise = torch.randn_like(repeated) * noise_scale 
                        input_padding = (repeated + noise).to(device)
                    elif padding == 'rm': # reverse_mirror
                        # mirrored = torch.flip(
                        #                     X_lag_sample[dim_inputseqlen - dim_outputseqlen : dim_inputseqlen], dims=[0]
                        #                 ).to(device)
                        # Mirror padding works by reflecting the sequence around its edge. Since you are adding padding to the beginning, reflecting the first few points creates a smooth transition that mimics the behavior of the original sequence.
                        mirrored = torch.flip(
                                            X_lag_sample[:dim_outputseqlen], dims=[0]
                                        ).to(device)
                        # print(mirrored.std())
                        noise_scale = mirrored.std() / 2  # Scale noise based on the mirrored part's standard deviation
                        noise = torch.randn_like(mirrored) * noise_scale 
                        input_padding = (mirrored + noise).to(device)
                    Y_sample_train = X_lag_sample[-dim_outputseqlen:]  
                    X_lag_sample_train = torch.cat(
                        (input_padding, X_lag_sample[: dim_inputseqlen - dim_outputseqlen]), dim=0
                    )
 
                    # Fine-tune model on the single sample
                    optimizer.zero_grad()
                    mean, variance, add_loss = model(
                        X_cov_sample_train, X_lag_sample_train, dim_outputseqlen, Y_sample_train, domain_sample, adapt_part
                    )
                    distr = Normal(mean, variance)
                    loss_sample = -distr.log_prob(Y_sample_train).mean()
                    if add_loss:
                        loss_sample += add_loss
                    # print(f"loss_sample={loss_sample}  proximal_loss={proximal_loss}")
                    # loss_sample = loss_sample + 0.1 * proximal_loss

                    loss_sample.backward()
                    optimizer.step()
 

                    # Test the fine-tuned model on the single sample
                    with torch.no_grad():
                        mean, variance, _ = model(
                            X_cov_sample,
                            X_lag_sample,
                            dim_outputseqlen,
                            Y_sample,
                            domain_sample
                        )
                        distr = Normal(mean, variance)
                        test_loss_sample = -distr.log_prob(Y_sample).mean()

                    # print(f"Sample {batch_idx} test loss: {test_loss_sample.item()}")
                    loss_batch = loss_batch + test_loss_sample

                    mean_batch.append(mean)
                    variance_batch.append(variance)
                    
                    # model.load_state_dict(original_state)

                # Convert mean_batch and variance_batch to tensors
                mean_batch = torch.cat(mean_batch, dim=1)  # Shape: [output_seq_len, batch_size, feature_dim]
                variance_batch = torch.cat(variance_batch, dim=1)  # Shape: [output_seq_len, batch_size, feature_dim]
                distr = Normal(mean_batch, variance_batch)
                loss_batch = loss_batch / X_cov.size(1)
            elif adapt and adapt_type == 'domain':
                original_state = model.state_dict()
                model.train()
                # pretrained_params = {name: param.clone().detach() for name, param in original_state.items()}
                # Group samples by domain
                unique_domains = torch.unique(domain)  # Identify unique domains
                loss_batch = 0

                mean_batch = torch.zeros_like(Y).to(device)  # To store predicted means
                variance_batch = torch.zeros_like(Y).to(device)  # To store predicted variances

                for domain_id in unique_domains:
                    # Filter samples belonging to the current domain
                    domain_mask = (domain == domain_id)  # Boolean mask for samples in the domain
                    X_cov_domain = X_cov[:, domain_mask, :]
                    X_lag_domain = X_lag[:, domain_mask, :]
                    Y_domain = Y[:, domain_mask, :]
                    domain_ids = domain[domain_mask]
                    if X_cov_domain.size(1) == 0:  # Skip if no samples for this domain
                        continue

                    # Prepare input data for the domain
                    X_cov_domain_train = pad_time_feat(X_cov_domain, dim_outputseqlen, dim_inputseqlen)
                    if padding == 'zero':
                        input_padding = torch.zeros_like(X_lag_domain[:dim_outputseqlen]).to(device)
                    elif padding == 'mean':
                        mean_value = X_lag_domain[:dim_inputseqlen - dim_outputseqlen].mean(dim=0)
                        input_padding = mean_value.unsqueeze(0).expand(dim_outputseqlen, -1, -1)
                    elif padding == 'repeat':
                        repeated = X_lag_domain[:dim_outputseqlen]
                        # print(f"repeated={repeated.shape}")
                        noise_scale = repeated.std(dim=0) / 2
                        # print(f"noise_scale={noise_scale.shape}")
                        noise = torch.randn_like(repeated) * noise_scale
                        input_padding = (repeated + noise).to(device)
                    # elif padding == 'rm':
                    #     mirrored = torch.flip(X_lag_domain[:dim_outputseqlen], dims=[0]).to(device)
                    #     noise_scale = mirrored.std() / 2
                    #     noise = torch.randn_like(mirrored) * noise_scale
                    #     input_padding = (mirrored + noise).to(device)
                    Y_domain_train = X_lag_domain[-dim_outputseqlen:]
                    X_lag_domain_train = torch.cat(
                        (input_padding, X_lag_domain[:dim_inputseqlen - dim_outputseqlen]), dim=0
                    )

                    # Fine-tune the model on the entire domain
                    optimizer.zero_grad()
                    mean, variance, add_loss = model(
                        X_cov_domain_train, X_lag_domain_train, dim_outputseqlen, Y_domain_train, domain_ids, adapt_part
                    )
                    distr = Normal(mean, variance)
                    loss_domain = -distr.log_prob(Y_domain_train).mean()
                    if add_loss:
                        loss_domain += add_loss

                    loss_domain.backward()
                    optimizer.step()


                     # Test the fine-tuned model on the same domain
                    with torch.no_grad():
                        mean, variance, _ = model(
                            X_cov_domain, X_lag_domain, dim_outputseqlen, Y_domain, domain_ids
                        )
                        distr = Normal(mean, variance)
                        test_loss_domain = -distr.log_prob(Y_domain).mean()

                    # Store the loss for the current domain
                    loss_batch = loss_batch + test_loss_domain
                    mean_batch[:, domain_mask, :] = mean
                    variance_batch[:, domain_mask, :] = variance
                    
                    # Restore the original model state after adaptation for the domain
                    model.load_state_dict(original_state)

                distr = Normal(mean_batch, variance_batch)
                loss_batch = loss_batch / X_cov.size(1)
            elif adapt and adapt_type.startswith('batch'):
                original_state = model.state_dict()  # Save the original model state for testing later
                model.train()

                # Define the batch size for adaptation
                adapt_batch_size = int(adapt_type[5:])  # You can adjust this value based on your requirements
                num_samples = X_cov.size(1)  # Total number of samples in the dataset
                loss_batch = 0
                mean_batch = torch.zeros_like(Y)
                variance_batch = torch.zeros_like(Y)
                # Iterate over the data in batches
                for start_idx in range(0, num_samples, adapt_batch_size):
                    # Determine the end of the batch
                    end_idx = min(start_idx + adapt_batch_size, num_samples)

                    # Slice the batch from the data
                    X_cov_batch = X_cov[:, start_idx:end_idx, :]
                    X_lag_batch = X_lag[:, start_idx:end_idx, :]
                    Y_batch = Y[:, start_idx:end_idx, :]
                    domain_batch = domain[start_idx:end_idx]

                    # Prepare input data for the batch
                    X_cov_batch_train = pad_time_feat(X_cov_batch, dim_outputseqlen, dim_inputseqlen)
                    if padding == 'zero':
                        input_padding = torch.zeros_like(X_lag_batch[:dim_outputseqlen]).to(device)
                    elif padding == 'mean':
                        mean_value = X_lag_batch[:dim_inputseqlen - dim_outputseqlen].mean(dim=0)
                        input_padding = mean_value.unsqueeze(0).expand(dim_outputseqlen, -1, -1)
                    elif padding == 'repeat':
                        repeated = X_lag_batch[:dim_outputseqlen]
                        noise_scale = repeated.std(dim=0) / 2
                        noise = torch.randn_like(repeated) * noise_scale
                        input_padding = (repeated + noise).to(device)
                    # elif padding == 'rm':
                    #     mirrored = torch.flip(X_lag_batch[:dim_outputseqlen], dims=[0]).to(device)
                    #     noise_scale = mirrored.std() / 2
                    #     noise = torch.randn_like(mirrored) * noise_scale
                    #     input_padding = (mirrored + noise).to(device)

                    Y_batch_train = X_lag_batch[-dim_outputseqlen:]
                    X_lag_batch_train = torch.cat(
                        (input_padding, X_lag_batch[:dim_inputseqlen - dim_outputseqlen]), dim=0
                    )

                    # Fine-tune the model on the batch
                    optimizer.zero_grad()
                    mean, variance, add_loss = model(
                        X_cov_batch_train, X_lag_batch_train, dim_outputseqlen, Y_batch_train, domain_batch, adapt_part
                    )
                    distr = Normal(mean, variance)
                    loss_batch = -distr.log_prob(Y_batch_train).mean()
                    if add_loss:
                        loss_batch += add_loss

                    loss_batch.backward()
                    optimizer.step()

                    # Test the fine-tuned model on the same batch
                    with torch.no_grad():
                        mean, variance, _ = model(
                            X_cov_batch, X_lag_batch, dim_outputseqlen, Y_batch, domain_batch
                        )
                        distr = Normal(mean, variance)
                        test_loss_batch = -distr.log_prob(Y_batch).mean()

                    loss_batch = loss_batch + test_loss_batch

                    # You can store these predictions if needed:
                    mean_batch[:, start_idx:end_idx, :] = mean
                    variance_batch[:, start_idx:end_idx, :] = variance

                    # Restore the original model state after adaptation for the batch
                    model.load_state_dict(original_state)
                distr = Normal(mean_batch, variance_batch)
                loss_batch = loss_batch / X_cov.size(1)
            else:
                with torch.no_grad():
                    mean, variance, _ = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
                    distr = Normal(mean, variance) 
                    loss_batch = -distr.log_prob(Y).mean()

        # Append loss, calculate quantiles
        loss += loss_batch.item()
        yhat = distr.sample([n_samples_dist])
        yhat *= scaleY
        yhat_q = torch.quantile(yhat, quantiles, dim=0)
        yhat_tot[:, :, i*batch_size:j, :] = yhat_q.detach().cpu().numpy()
        
    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    yhat_tot = np.clip(yhat_tot, data_min, data_max)

    if metrics:
        output = 0
        y, yhat = y_tot[:, :, output], yhat_tot[:, :, :, output]
        df = calc_metrics(yhat, y, quantiles.cpu().numpy())
            
    return model, loss, yhat_tot, y_tot, x_tot, df


def loop_fixed_window_insnorm(model, data, optimizer, batch_size, id_samples, train, metrics=True, scaling=True, manipulate_val_data=False,generated_data=None):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    num_forecasts = len(quantiles)
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop
    start = time.time()
    for i, (X, Y) in enumerate(data_generator):
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])

        Y = Y[-dim_outputseqlen:]
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()            
        # Create lags and covariate tensors
        
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        X_cov = X[:, :, :dim_cov]
        X_lag = X[:dim_inputseqlen, :, -dim_lag:]

        if scaling:
            means = X_lag.mean(0, keepdim=True).detach() # [1,batch_size,1]
            X_lag = X_lag - means
            stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
            
            X_lag /= stdev

            Y = Y - means
            Y /= stdev
            means = means.to(device)
            stdev = stdev.to(device)
 
        X_cov, X_lag, Y, domain = X_cov.to(device), X_lag.to(device), Y.to(device), domain.to(device)
        # scaleY = scaleY.to(device)
        if train:
            optimizer.zero_grad()
            mean, variance, add_loss = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(mean, variance) 
            loss_batch = -distr.log_prob(Y).mean()
            if add_loss:
                loss_batch += add_loss
            loss_batch.backward()
            optimizer.step()
        else:                        
            with torch.no_grad():
                mean, variance, _ = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
                distr = Normal(mean, variance) 
                loss_batch = -distr.log_prob(Y).mean()

        # Append loss, calculate quantiles
        loss += loss_batch.item()
        yhat = distr.sample([n_samples_dist])
        if scaling:
            yhat = yhat * stdev#.permute(1,0,2).contiguous()
            yhat = yhat + means#.permute(1,0,2).contiguous()
        # yhat *= scaleY
        yhat_q = torch.quantile(yhat, quantiles, dim=0)
        yhat_tot[:, :, i*batch_size:j, :] = yhat_q.detach().cpu().numpy()
        
    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    yhat_tot = np.clip(yhat_tot, data_min, data_max)

    if metrics:
        output = 0
        y, yhat = y_tot[:, :, output], yhat_tot[:, :, :, output]
        df = calc_metrics(yhat, y, quantiles.cpu().numpy())
            
    return model, loss, yhat_tot, y_tot, x_tot, df


def loop_llm(model, data, optimizer, batch_size, id_samples, train, metrics=True, scaling=False):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    # num_forecasts = len(quantiles)
    num_forecasts = 1
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    
    yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    # n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop
    start = time.time()
    for i, (X, Y) in enumerate(data_generator):
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])
        Y = Y[-dim_outputseqlen:]
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()            
        # Create lags and covariate tensors
        if scaling:
            scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
            X[:, :, -dim_lag:] /= scaleY
            Y /= scaleY[:,[-1]]
        else:
            scaleY = torch.tensor([1.0])
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        X_cov = X[:, :, :dim_cov]
        # X_lag = X[:window, :, -dim_lag:]
        X_lag = X[:dim_inputseqlen, :, -dim_lag:]

        X_cov, X_lag, Y, domain = X_cov.to(device), X_lag.to(device), Y.to(device), domain.to(device)
        scaleY = scaleY.to(device)

        if train:
            optimizer.zero_grad()
            y_hat, supervised_loss, loss_batch = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            loss_batch.backward()
            optimizer.step()
        else:          
            with torch.no_grad():
                y_hat, supervised_loss, loss_batch = model(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
             
        # Append loss, calculate quantiles
        loss += supervised_loss.item()
        y_hat *= scaleY
        yhat_tot[:, :, i*batch_size:j, :] = y_hat.detach().cpu().numpy()
       
    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    yhat_tot = np.clip(yhat_tot, data_min, data_max)

    if metrics:
        output = 0
        y, yhat = y_tot[:, :, output], yhat_tot[:, :, :, output]
        df = calc_point_metrics(yhat, y)
            
    return model, loss, yhat_tot, y_tot, x_tot, df
 

# previous name loop_llm_pretrain
def loop_latent_pretrain(model, data, optimizer, batch_size, id_samples, train, metrics=False, scaling=False):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    num_samples = len(id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size)
    # Quantile forecasting
    quantiles = torch.arange(1, 10, dtype=torch.float32, device=device) / 10
    # num_forecasts = len(quantiles)
    num_forecasts = 1
    # Initiate dimensions and book-keeping variables
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    
    # yhat_tot = np.zeros((num_forecasts, data.dim_outputseqlen, num_samples, dim_output), dtype='float32')
    y_tot = np.zeros((dim_outputseqlen, num_samples, dim_output), dtype='float32')        
    x_tot = np.zeros((window, num_samples, dim_input), dtype='float32')
    loss = 0
    # n_samples_dist = 1000
    # Datamax
    data_max = 1e4
    data_min = -1e4 if data.name.startswith('same') else 0
    # Loop
    start = time.time()
    for i, (X, Y) in enumerate(data_generator):
        j = np.min(((i + 1) * batch_size, len(id_samples)))
        # Permute to [seqlen x batch x feature] and transfer to device
        X, Y = X.permute(1, 0, 2), Y.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])
        Y = Y[-dim_outputseqlen:]
        # Fill bookkeeping variables
        y_tot[:, i*batch_size:j] = Y.detach().numpy()
        x_tot[:, i*batch_size:j] = X[:window].detach().numpy()  
        if scaling:
            scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
            X[:, :, -dim_lag:] /= scaleY
            Y /= scaleY[:,[-1]]
        else:
            scaleY = torch.tensor([1.0])
        domain = X[0, :, 0]
        X = X[:, :, 1:]
        X_cov = X[:, :, :dim_cov]
        X_lag = X[:dim_inputseqlen, :, -dim_lag:]
        
        # if scaling:
        #     means = X_lag.mean(0, keepdim=True).detach() # [1,batch_size,1]
        #     X_lag = X_lag - means
        #     stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
            
        #     X_lag /= stdev

        #     Y = Y - means
        #     Y /= stdev
        #     means = means.to(device)
        #     stdev = stdev.to(device)

        X_cov, X_lag, Y, domain, scaleY = X_cov.to(device), X_lag.to(device), Y.to(device), domain.to(device), scaleY.to(device) 
        
        if train:
            optimizer.zero_grad()
            y_hat, supervised_loss, loss_batch = model.pretrain_z(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
            loss_batch.backward()
            optimizer.step()
        else:          
            with torch.no_grad():
                y_hat, supervised_loss, loss_batch = model.pretrain_z(X_cov, X_lag, dim_outputseqlen, Y, domain) # (#out, #batch, 1), (#out, #batch, 1)
  
        loss += supervised_loss.item()
        y_hat *= scaleY

    end = time.time()
    print(f'{"  Train" if train else "  Validation/Test"} loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
 
    return model, loss, None, None, None, None
 

def domain_batching(domains, X, Y, batch_size): 
    # batchify each domain
    domains_batches_left = {}
    domains_batches = {}
    domain_ids, inverse_indices = torch.unique(domains.long(), sorted=True, return_inverse=True)
    
    for i, did in enumerate(domain_ids):
        sel_idx = (inverse_indices==i).nonzero(as_tuple=False)
        sel_X = X[sel_idx]
        sel_Y = Y[sel_idx]
        splitted_X = torch.split(sel_X, batch_size)
        splitted_Y = torch.split(sel_Y, batch_size)
        domains_batches_left[did.item()] = len(splitted_X)
        domains_batches[did.item()] = [splitted_X, splitted_Y] 
    return domains_batches, domains_batches_left

 
def loop_fish(model, data, optimizer, batch_size, id_samples, train, metrics, scaling=True, meta_lr=0.01, params=None):
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size=len(id_samples))
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov,  dim_lag = data.d_cov,  data.d_lag
    
    loss = 0
    start = time.time()
    for _, (all_X, all_Y) in enumerate(data_generator):
        domains_batches, domains_batches_left = domain_batching(all_X[:, 0, 0], all_X, all_Y, batch_size)
        opt = getattr(optim, 'Adam')
        model.train()
        opt_inner_pre = None
        domains_batches_left_copy = copy.deepcopy(domains_batches_left)
        domains = list(domains_batches_left_copy.keys())
        i = 0
        meta_steps = 1
        reload_inner_optim = True
        while sum([v > 0 for v in domains_batches_left_copy.values()]) > meta_steps:
            i += 1
            # permute domains
            random.shuffle(domains)
            # model_inner = copy.deepcopy(model)
            model_inner = type(model)(*params).to(device) 
            model_inner.load_state_dict(model.state_dict())
            model_inner.train()

            opt_inner = opt(model_inner.parameters()) 
            if opt_inner_pre is not None and reload_inner_optim:
                opt_inner.load_state_dict(opt_inner_pre)
        
            # inner loop update
            for domain in domains_batches:
                if domains_batches_left_copy[domain] == 0:
                    continue

                cur_batch_id = random.randint(0,domains_batches_left_copy[domain]-1)
                X, Y = domains_batches[domain][0][cur_batch_id], domains_batches[domain][1][cur_batch_id]
                domains_batches_left_copy[domain] -= 1

                X, Y = X.squeeze(1).permute(1, 0, 2), Y.squeeze(1).permute(1, 0, 2)
                Y = Y[-dim_outputseqlen:]
                if X.size(1) == 1:
                    continue
                if scaling:
                    scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
                    X[:, :, -dim_lag:] /= scaleY
                    Y /= scaleY 
                else: 
                    scaleY = torch.tensor([1.0])
                X = X[:, :, 1:]
                # X_emb = X[:, :, :dim_emb].long()
                X_cov = X[:, :, :dim_cov]
                # X_lag = X[:window, :, -dim_lag:]
                X_lag = X[:dim_inputseqlen, :, -dim_lag:]

                X_cov, X_lag, Y, scaleY = X_cov.to(device), X_lag.to(device), Y.to(device), scaleY.to(device)

                opt_inner.zero_grad()
                loc, scale, _ = model_inner(X_cov, X_lag, dim_outputseqlen, Y) # (#out, #batch, 1), (#out, #batch, 1)
                distr = Normal(loc, scale)
                loss_batch = -distr.log_prob(Y).mean()
                loss_batch.backward()
                opt_inner.step()
                loss += loss_batch.item()
            opt_inner_pre = opt_inner.state_dict()
            # fish update
            meta_weights = fish_step(meta_weights=model.state_dict(),
                                inner_weights=model_inner.state_dict(),
                                meta_lr=meta_lr / meta_steps)
            model.reset_weights(meta_weights)
        
    end = time.time()
    print(f'Train loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    return model 


def loop_fish_point(model, data, optimizer, batch_size, id_samples, train, metrics, scaling=True, meta_lr=0.01, params=None):
    device = next(model.parameters()).device
    data_subset = torchdata.Subset(data, id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size=len(id_samples))
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_emb, dim_cov,  dim_lag = data.d_emb, data.d_cov,  data.d_lag
    
    loss = 0
    start = time.time()
    for _, (all_X, all_Y) in enumerate(data_generator):
        domains_batches, domains_batches_left = domain_batching(all_X[:, 0, 0], all_X, all_Y, batch_size)
        opt = getattr(optim, 'Adam')
        model.train()
        opt_inner_pre = None
        domains_batches_left_copy = copy.deepcopy(domains_batches_left)
        domains = list(domains_batches_left_copy.keys())
        i = 0
        meta_steps = 1
        reload_inner_optim = True
        while sum([v > 0 for v in domains_batches_left_copy.values()]) > meta_steps:
            i += 1
            # permute domains
            random.shuffle(domains)
            # model_inner = copy.deepcopy(model)
            model_inner = type(model)(*params).to(device) 
            model_inner.load_state_dict(model.state_dict())
            model_inner.train()

            opt_inner = opt(model_inner.parameters()) 
            if opt_inner_pre is not None and reload_inner_optim:
                opt_inner.load_state_dict(opt_inner_pre)
        
            # inner loop update
            for domain in domains_batches:
                if domains_batches_left_copy[domain] == 0:
                    continue

                cur_batch_id = random.randint(0,domains_batches_left_copy[domain]-1)
                X, Y = domains_batches[domain][0][cur_batch_id], domains_batches[domain][1][cur_batch_id]
                domains_batches_left_copy[domain] -= 1

                X, Y = X.squeeze(1).permute(1, 0, 2), Y.squeeze(1).permute(1, 0, 2)
                Y = Y[-dim_outputseqlen:]
                if X.size(1) == 1:
                    continue
                if scaling:
                    scaleY = 1 + X[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
                    X[:, :, -dim_lag:] /= scaleY
                    Y /= scaleY 
                else: 
                    scaleY = torch.tensor([1.0])
                X = X[:, :, 1:]
                X_cov = X[:, :, :dim_cov]
                # X_lag = X[:window, :, -dim_lag:]
                X_lag = X[:dim_inputseqlen, :, -dim_lag:]

                X_cov, X_lag, Y, scaleY = X_cov.to(device), X_lag.to(device), Y.to(device), scaleY.to(device)

                opt_inner.zero_grad()
                y_hat, loss_batch, loss_batch = model_inner(X_cov, X_lag, dim_outputseqlen, Y) # (#out, #batch, 1), (#out, #batch, 1)
                # distr = Normal(loc, scale)
                # loss_batch = -distr.log_prob(Y).mean()
                # loss_batch.backward()
                opt_inner.step()
                loss += loss_batch.item()
            opt_inner_pre = opt_inner.state_dict()
            # fish update
            meta_weights = fish_step(meta_weights=model.state_dict(),
                                inner_weights=model_inner.state_dict(),
                                meta_lr=meta_lr / meta_steps)
            model.reset_weights(meta_weights)
        
    end = time.time()
    print(f'Train loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      
    return model 

 
 
'''
Model-Agnostic Meta-Learning
Algorithm 1 / Equation (3) from: https://arxiv.org/pdf/1710.03463.pdf
'''

def split_meta_train_test(domains, X, Y, num_meta_test=2): 
    # print(X.shape,Y.shape,'X, Y')
    # batchify each domain
    # domains_batches_left = {}
    # domains_batches = {}
    domain_ids, inverse_indices = torch.unique(domains.long(), sorted=True, return_inverse=True)
    n_domains = len(domain_ids)
    perm = torch.randperm(n_domains).tolist()
    # print(perm)
    meta_train, meta_test = None, None
    X_by_domains = []
    Y_by_domains = []
    min_size = 1e10
    for i, did in enumerate(domain_ids):
        # print(i,'==')
        sel_idx = (inverse_indices==i).nonzero(as_tuple=False)
        sel_X = X[sel_idx]
        sel_Y = Y[sel_idx]
        min_size = min(min_size, sel_X.size(0))
        # print('sel_X',sel_X.shape,'sel_Y',sel_Y.shape)
        X_by_domains.append(sel_X)
        Y_by_domains.append(sel_Y)
    try:
        X_by_domains = torch.cat(X_by_domains,1)
        Y_by_domains = torch.cat(Y_by_domains,1)
    except:
        # print('here')
        # print('min_size',min_size)
        X_by_domains_new = []
        Y_by_domains_new = []
        for i in range(len(X_by_domains)):
            X_by_domains_new.append(X_by_domains[i][:min_size])
            Y_by_domains_new.append(Y_by_domains[i][:min_size])
        X_by_domains = torch.cat(X_by_domains_new,1)
        Y_by_domains = torch.cat(Y_by_domains_new,1)
    # print('X_by_domains',X_by_domains.shape,'Y_by_domains',Y_by_domains.shape)
    pairs = []
    meta_train = perm[:(n_domains-num_meta_test)]
    meta_test = perm[-num_meta_test:]
    # print('meta_train',meta_train)
    # print('meta_test',meta_test)
    for i,j in zip(meta_train, cycle(meta_test)):
        # print(i,j)
        xi, yi = X_by_domains[:,i], Y_by_domains[:,i]
        xj, yj = X_by_domains[:,j], Y_by_domains[:,j]
        # print(xi.shape,yi.shape,xj.shape,yj.shape)
        min_n = min(len(xi), len(xj))
        pairs.append(((xi[:min_n], yi[:min_n]), (xj[:min_n], yj[:min_n])))

    return pairs, n_domains 

def loop_mldg(model, data, optimizer, batch_size, id_samples, train, metrics, lr, mldg_beta, scaling=True):
    model = model.train() if train else model.eval()
    device = next(model.parameters()).device
    # data_subset = torchdata.Subset(data, id_samples)
    data_subset = torchdata.Subset(data, id_samples)
    data_generator = torchdata.DataLoader(data_subset, batch_size=len(id_samples))
 
    dim_input, dim_output, dim_inputseqlen, dim_outputseqlen, window = data.dim_input, data.dim_output, data.dim_inputseqlen, data.dim_outputseqlen, data.window
    dim_cov, dim_lag = data.d_cov, data.d_lag
    
    loss = 0 
    start = time.time()

    num_meta_test = 2 
    n_batches = None
    objective = 0

    optimizer.zero_grad()
    for p in model.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)

   
    for _, (all_X, all_Y) in enumerate(data_generator):
        # print(all_X.shape, all_Y.shape,'all_X.shape, all_Y.shape')
        pairs, n_batches = split_meta_train_test(all_X[:, 0, 0], all_X, all_Y, num_meta_test)
        for (xi, yi), (xj, yj) in pairs:
            Xi, Yi = xi.permute(1, 0, 2), yi.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])
            Yi = Yi[-dim_outputseqlen:]
            # print('Xi.shape, Yi.shape',Xi.shape, Yi.shape)
            Xj, Yj = xj.permute(1, 0, 2), yj.permute(1, 0, 2) # X torch.Size([150, 128, 15]) Y torch.Size([30, 128, 1])
            Yj = Yj[-dim_outputseqlen:]

            if scaling:
                scaleYi = 1 + Xi[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
                Xi[:, :, -dim_lag:] /= scaleYi
                Yi /= scaleYi[:,[-1]]
                scaleYj = 1 + Xj[:dim_inputseqlen, :, -dim_lag:].mean(dim = 0) # torch.Size([128, 8])
                Xj[:, :, -dim_lag:] /= scaleYj
                Yj /= scaleYj[:,[-1]]
            else:
                scaleYi = torch.tensor([1.0])
                scaleYj = torch.tensor([1.0])

            # Xi_emb = Xi[:, :, :dim_emb].long()
            Xi = Xi[:, :, 1:]
            Xi_cov = Xi[:, :, :dim_cov]
            Xi_lag = Xi[:window, :, -dim_lag:]

            # Xj_emb = Xj[:, :, :dim_emb].long()
            Xj = Xj[:, :, 1:]
            Xj_cov = Xj[:, :, :dim_cov]
            Xj_lag = Xj[:window, :, -dim_lag:]

            Xi_cov, Xi_lag, Yi = Xi_cov.to(device), Xi_lag.to(device), Yi.to(device)
            scaleYi = scaleYi.to(device)

            Xj_cov, Xj_lag, Yj = Xj_cov.to(device), Xj_lag.to(device), Yj.to(device)
            scaleYj = scaleYj.to(device)

            # fine tune clone-network on task "i"
            inner_net = copy.deepcopy(model)
            # model.train()
            inner_opt = torch.optim.Adam(
                inner_net.parameters(),
                lr=lr,
                # weight_decay=self.hparams['weight_decay']
            )

            # inner_obj = F.cross_entropy(inner_net(xi), yi)
            loc, scale = inner_net(Xi_cov, Xi_lag, dim_outputseqlen, Yi) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(loc, scale)
            inner_obj = loss_batch = -distr.log_prob(Yi).mean()
            inner_opt.zero_grad()
            inner_obj.backward()
            inner_opt.step()

            # The network has now accumulated gradients Gi
            # The clone-network has now parameters P - lr * Gi
            for p_tgt, p_src in zip(model.parameters(),
                                    inner_net.parameters()):
                if p_src.grad is not None:
                    p_tgt.grad.data.add_(p_src.grad.data / n_batches)

            # `objective` is populated for reporting purposes
            objective += inner_obj.item()

            # loss_inner_j = F.cross_entropy(inner_net(xj), yj) # amy todo

            loc, scale = inner_net(Xj_cov, Xj_lag, dim_outputseqlen, Yj) # (#out, #batch, 1), (#out, #batch, 1)
            distr = Normal(loc, scale)
            loss_inner_j = loss_batch = -distr.log_prob(Yj).mean()
            grad_inner_j = autograd.grad(loss_inner_j, inner_net.parameters(),
                allow_unused=True)
            
            # `objective` is populated for reporting purposes
            objective += (mldg_beta * loss_inner_j).item()

            for p, g_j in zip(model.parameters(), grad_inner_j):
                if g_j is not None:
                    p.grad.data.add_(
                        mldg_beta * g_j.data / n_batches)
            
            objective /= n_batches
            optimizer.step()
 
        
    end = time.time()
    print(f'Train loss: {loss/len(data_generator):.4f} Time: {end-start:.5f}s')      

    return model
