#!/bin/bash
  

# Input parameters
read -p "Enter python file: " -a python_file
read -p "Enter dataset names (separated by spaces): " -a dataset_names
read -p "Enter models (separated by spaces): " -a models
read -p "Enter GPU: (pascalxp:1) " gpu
read -p "Enter wether run another time to get the final results? Y/n: " repeat


# # Check if input is empty
if [[ -z "$gpu" ]]; then
    gpu="pascalxp:1"
else
    gpu=$gpu
fi

# Iterate over the parameters
for ((i=0; i<${#dataset_names[@]}; i++)); do
    dataset_name="${dataset_names[i]}"
    for ((j=0; j<${#models[@]}; j++)); do

        model="${models[j]}"
        # Run the Python command with the current set of parameters
        echo "srun -p gpu --time=36:00:00 --gres=gpu:$gpu --mem=10G python $python_file.py " "$dataset_name" "$model.csv" $model
        srun -p gpu --time=36:00:00 --gres=gpu:"$gpu" --mem=10G python $python_file.py  "$dataset_name" "$model.csv" $model
        if [[ "$repeat" == "Y" ]]; then
            echo "srun -p gpu --time=36:00:00 --gres=gpu:$gpu --mem=10G python $python_file.py " "$dataset_name" "$model.csv" $model
            srun -p gpu --time=36:00:00 --gres=gpu:"$gpu" --mem=10G python $python_file.py  "$dataset_name" "$model.csv" $model
        fi
    done
done