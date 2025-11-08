#!/usr/bin/env bash
set -e

# Minimal training run on the custom PettingZoo battlefield environment
# Adjust hyperparameters as needed.

env="battlefield"
scenario="battlefield_v0"
num_agents=6   # 3 red + 3 blue
algo="mappo"
exp="bf_longrun"
seed_max=1

# Enable GPU usage
device="cuda:0"

# Increase parallel training threads
n_rollout_threads=64

# Updated hyperparameters
num_mini_batch=4
ppo_epoch=5
entropy_coef=0.01
clip_param=0.2
gamma=0.99
gae_lambda=0.95
lr=3e-4

# Safe RL (Lagrangian) settings (temporarily disabled)
use_lagrangian_cost=0           # set 1 to enable Lagrangian penalty; 0 disables and omits the flag
cost_budget=0.05                # target avg cost per blue agent-step
lambda_lr=0.01                  # dual variable learning rate

save_interval=100  # Save checkpoint every 100 updates

echo "env=${env} scenario=${scenario} algo=${algo} exp=${exp} seeds=${seed_max}"
for seed in $(seq ${seed_max}); do
  echo "seed=${seed}"
  # Conditionally include the --use_lagrangian_cost flag
  extra_flags=""
  if [ "${use_lagrangian_cost}" = "1" ]; then
    extra_flags="--use_lagrangian_cost"
  fi

  python train/train.py \
    --env_name ${env} \
    --scenario_name ${scenario} \
    --algorithm_name ${algo} \
    --experiment_name ${exp} \
    --seed ${seed} \
    --n_training_threads 1 \
    --n_rollout_threads ${n_rollout_threads} \
    --episode_length 200 \
    --num_env_steps $((10000 * 200 * ${n_rollout_threads})) \
    --save_interval ${save_interval} \
    --num_mini_batch ${num_mini_batch} \
    --ppo_epoch ${ppo_epoch} \
    --entropy_coef ${entropy_coef} \
    --clip_param ${clip_param} \
    --gamma ${gamma} \
    --gae_lambda ${gae_lambda} \
    --lr ${lr} \
  ${extra_flags} \
  --cost_budget ${cost_budget} \
  --lambda_lr ${lambda_lr} \
    --use_ReLU \
    --gain 0.01 \
    --device ${device}
done
