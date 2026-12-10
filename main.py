import sys
import yaml
import json
import time
import argparse
import pandas as pd

# 引数定義（proposed_main.py と同じ形。スイープを for ループ1本で回せるようにする）
parser = argparse.ArgumentParser()
parser.add_argument("config", type=str)
parser.add_argument("--cuda", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--alpha", type=float, default=None)
parser.add_argument("--num_steps", type=int, default=None)
parser.add_argument("--exp_id", type=str, default=None)

args = parser.parse_args()

config = yaml.safe_load(open(args.config)) # custom hyperparams

# override（指定されたときだけ上書き）
if args.cuda is not None:
    config["cuda"] = args.cuda
if args.seed is not None:
    config["seed"] = args.seed
if args.alpha is not None:
    config["alpha"] = args.alpha
if args.num_steps is not None:
    config["num_steps"] = args.num_steps
if args.exp_id is not None:
    config["exp_id"] = args.exp_id

print(config)

import os
cores = str(config['cores'])
os.environ["OMP_NUM_THREADS"] = cores # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = cores # export OPENBLAS_NUM_THREADS=4 
os.environ["MKL_NUM_THREADS"] = cores # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = cores # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = cores # export NUMEXPR_NUM_THREADS=6

import random
import datetime
import gymnasium as gym
import numpy as np
import itertools
import torch
from sac import SAC
from replay_memory import ReplayMemory

env_names = {
    "Ant-v4": 'ant',
    "Hopper-v4": 'hopper',
    "HalfCheetah-v4": 'halfcheetah', 
    "Humanoid-v4": 'humanoid',
    "Walker2d-v4": 'walker2d',
    "Swimmer-v4": 'swimmer',
    "Reacher-v4": 'reacher', "Pusher-v4": 'pusher', "InvertedDoublePendulum-v4": 'inverteddoublependulum'
}

import time


version = 'v1' if not config['automatic_entropy_tuning'] else 'v2'

if config['exp_id'] != 'debug':
    dir = '../common/vanilla_SAC_log/{}/'.format(config['seed'])
    os.makedirs(dir, exist_ok=True)
    log_file = dir + env_names[config['env_name']] + '_' + version + '.txt'
    print(log_file)
    # sys.stdout = open(log_file, 'w')

start_time = time.time()
current_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
save_path = 'models/' + config['exp_id'] + '/' + str(config['alpha']) + '/' + version + '/' + str(config['seed']) + '/'
print(save_path)
os.makedirs(save_path, exist_ok=True)
# 実行を始めた時点で、このディレクトリが何の設定の実行かを残す。集約スクリプトがこれを読む。
# かかった時間は同時に回す本数で変わり手法の比較に使えないので、記録しない
summary_path = os.path.join(save_path, 'experiment_summary.json')
with open(summary_path, 'w') as f:
    json.dump({'config_contents': config}, f, indent=2)
print(f"Experiment summary saved to: {summary_path}")
    
print(config)
print(os.getpid())

env = gym.make(config['env_name'])
env.reset(seed=config['seed'])
env.action_space.seed(config['seed'])
env.observation_space.seed(config['seed'])

eval_env = gym.make(config['env_name'])
eval_env.reset(seed=config['seed'])
eval_env.action_space.seed(config['seed'])
eval_env.observation_space.seed(config['seed'])

torch.manual_seed(config['seed'])
np.random.seed(config['seed'])
random.seed(config['seed'])

if torch.cuda.is_available():
    torch.cuda.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

agent = SAC(env.observation_space.shape[0], env.action_space, config, config['alpha'])

memory = ReplayMemory(config['replay_size'], config['seed'])

temp_step = []
seed_2021 = []
seed_2022 = []
seed_2023 = []
seed_2024 = []
seed_2025 = []
avg_rewards = []
seed_2021_episode = []
seed_2022_episode = []
seed_2023_episode = []
seed_2024_episode = []
seed_2025_episode = []
policy_losses = []
critic_1_losses = []
critic_2_losses = []
ent_losses = []
sum_alphas = []
total_numsteps = 0
updates = 0
test_step = 1000

for i_episode in itertools.count(1):
    episode_reward = 0
    episode_steps = 0
    done = False
    
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        state, _ = reset_result  
    else:
        state = reset_result 

    acc_log_alpha = 0.
    while not done:
        if total_numsteps > config['num_steps']:
            break
        if config['start_steps'] > total_numsteps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        if len(memory) > config['batch_size']:
            for i in range(config['updates_per_step']):
                critic_1_loss, critic_2_loss, policy_loss, ent_loss, alpha = agent.update_parameters(memory, config['batch_size'], updates)
                updates += 1
                acc_log_alpha += np.log(alpha)

        step_result = env.step(action)
        if len(step_result) == 5:  
            next_state, reward, terminated, truncated, _ = step_result
            done = terminated or truncated
        else: 
            next_state, reward, done, _ = step_result   
        
        # print(state, action, reward)
        episode_steps += 1
        total_numsteps += 1
        episode_reward += reward
        # print(total_numsteps, reward)

        max_episode_steps = getattr(env, '_max_episode_steps', getattr(env.spec, 'max_episode_steps', 1000))
        mask = 1 if episode_steps == max_episode_steps else float(not done)

        memory.push(state, action, reward, next_state, mask)
        state = next_state
        # print(mask)

        if total_numsteps > test_step and config['eval'] == True:
            print("Evaluation Time!")
            test_step += 1000
            avg_reward = 0.
            episodes = 5
            test_part_reward = []
            test_episode_steps = []
            for j in range(episodes):
                test_reset_result = eval_env.reset(seed=config['seed']+ j)
                # print(config['seed']+ j)
                if isinstance(test_reset_result, tuple):
                    test_state, _ = test_reset_result
                else:
                    test_state = test_reset_result
                    
                test_episode_reward = 0
                test_done = False
                test_episode = 0
                # print(test_state)
                while not test_done:
                    test_action = agent.select_action(test_state, eval=True)
                    
                    test_step_result = eval_env.step(test_action)
                    if len(test_step_result) == 5:
                        test_next_state, test_reward, test_terminated, test_truncated, _ = test_step_result
                        test_done = test_terminated or test_truncated
                    else:
                        test_next_state, test_reward, test_done, _ = test_step_result
                        
                    test_episode_reward += test_reward
                    test_state = test_next_state
                    test_episode += 1
                test_part_reward.append(test_episode_reward)
                test_episode_steps.append(test_episode)
            print(test_part_reward)
            print(test_episode_steps)

            avg_reward = np.mean(test_part_reward)

            temp_step.append(total_numsteps-1)
            seed_2021.append(test_part_reward[0])
            seed_2022.append(test_part_reward[1])
            seed_2023.append(test_part_reward[2])
            seed_2024.append(test_part_reward[3])
            seed_2025.append(test_part_reward[4])
            avg_rewards.append(avg_reward)
            seed_2021_episode.append(test_episode_steps[0])
            seed_2022_episode.append(test_episode_steps[1])
            seed_2023_episode.append(test_episode_steps[2])
            seed_2024_episode.append(test_episode_steps[3])
            seed_2025_episode.append(test_episode_steps[4])
            policy_losses.append(policy_loss if 'policy_loss' in locals() else None)
            critic_1_losses.append(critic_1_loss if 'critic_1_loss' in locals() else None)
            critic_2_losses.append(critic_2_loss if 'critic_2_loss' in locals() else None)
            ent_losses.append(ent_loss if 'ent_loss' in locals() else None)
            sum_alphas.append(alpha if 'alpha' in locals() else None)

            print("----------------------------------------")
            print("Total_numsteps: {}, Avg. Reward: {}".format(total_numsteps, round(avg_reward, 2)))
            if config['automatic_entropy_tuning']:
                print("Test Log Alpha: {}".format(agent.log_alpha.item()))
            print("----------------------------------------")
    # print(episode_reward)
    if total_numsteps > config['num_steps']:
        break

    # print("Episode: {}, total numsteps: {}, episode steps: {}, reward: {} mean log alpha {}".format(
    #     i_episode, total_numsteps, episode_steps, round(episode_reward, 2), acc_log_alpha / episode_steps
    #     ))

df_eval = pd.DataFrame({
    'step': temp_step,
    'seed_2021': seed_2021,
    'seed_2022': seed_2022,
    'seed_2023': seed_2023,
    'seed_2024': seed_2024,
    'seed_2025': seed_2025,
    'avg_reward': avg_rewards,
    'seed_2021_episode': seed_2021_episode,
    'seed_2022_episode': seed_2022_episode,
    'seed_2023_episode': seed_2023_episode,
    'seed_2024_episode': seed_2024_episode,
    'seed_2025_episode': seed_2025_episode,
    'policy_loss': policy_losses,
    'critic1_loss': critic_1_losses,
    'critic2_loss': critic_2_losses,
    'ent_loss': ent_losses,
    'alpha': sum_alphas
})
df_eval.to_csv(os.path.join(save_path, 'eval_metrics.csv'), index=False)

agent.save_model(save_path, config['env_name'], suffix = None)
env.close()

