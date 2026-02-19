import pickle

import numpy as np
import gymnasium as gym
import random




pos_bins = np.linspace(-1.2, 0.6, 300)
vel_bins = np.linspace(-0.07, 0.07, 300)


G = 0.7
actions = [0, 1, 2]


alpha = 0.1
epsilon = 0.7
num_episodes = 75000




def continuous_to_discrete(state):
    position, velocity = state

    pos_idx = np.digitize(position, pos_bins) - 1
    vel_idx = np.digitize(velocity, vel_bins) - 1

    pos_idx = min(pos_idx, len(pos_bins) - 2)
    vel_idx = min(vel_idx, len(vel_bins) - 2)

    return (pos_bins[pos_idx], vel_bins[vel_idx])


import numpy as np
# Create our training environment - a cart with a pole that needs balancing
with open("Q_1.pickle", 'rb') as f:    # 'rb' - чтение
    Q = pickle.load(f)

def get_policy_from_q(state):
    state_key = (state[0], state[1])
    q_values = [Q[(state_key, a)] for a in actions]
    best_value = max(q_values)
    best_actions = [a for a, q in zip(actions, q_values) if q == best_value]
    return random.choice(best_actions)






env = gym.make("MountainCar-v0", render_mode="human", goal_velocity=0.1)

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)

print(f"Starting observation: {observation}")
# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

episode_over = False
total_reward = 0

while not episode_over:
    # Choose an action: 0 = push cart left, 1 = push cart right
    action = get_policy_from_q(continuous_to_discrete(observation))  # Random action for now - real agents will be smarter!

    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    if observation[0] >= 0.5:
        break

    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    total_reward += reward
    episode_over = terminated or truncated

print(f"Episode finished! Total reward: {total_reward}")
env.close()
