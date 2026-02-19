import json
import math
import pickle

import numpy as np
import gymnasium as gym
import random
from collections import defaultdict

pos_bins = np.linspace(-1.2, 0.6, 300)
vel_bins = np.linspace(-0.07, 0.07, 300)


G = 0.7
actions = [0, 1, 2]


alpha = 0.1
epsilon = 0.7
num_episodes = 75000

Q = defaultdict(float)



def continuous_to_discrete(state):
    position, velocity = state

    pos_idx = np.digitize(position, pos_bins) - 1
    vel_idx = np.digitize(velocity, vel_bins) - 1

    pos_idx = min(pos_idx, len(pos_bins) - 2)
    vel_idx = min(vel_idx, len(vel_bins) - 2)

    return (pos_bins[pos_idx], vel_bins[vel_idx])


def get_action(state, epsilon):
    if random.random() < epsilon:
        return random.choice(actions)
    else:
        state_key = (state[0], state[1])
        q_values = [Q[(state_key, a)] for a in actions]
        best_value = max(q_values)
        best_actions = [a for a, q in zip(actions, q_values) if q == best_value]
        return random.choice(best_actions)


env = gym.make("MountainCar-v0")
max_pos = -1.2
rew = 0
class_rew = 0
for episode in range(num_episodes):
    if episode % 500 == 0:
        print(f"Ep {episode}/{num_episodes}, {epsilon}, {max_pos}, {rew/500}, {class_rew/500}")
        epsilon = max(0.01, epsilon * 0.95)
        rew = 0
        class_rew = 0


    episode_data = []

    state, _ = env.reset()
    state_disc = continuous_to_discrete(state)
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = get_action(state_disc, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)

        if next_state[0] >= 0.5:
            reward = 1000
            terminated = True
        else:
            class_rew += -1
            reward = abs(next_state[1])*5 - abs(0.5 - next_state[0])
        next_state_disc = continuous_to_discrete(next_state)
        if max_pos < next_state[0]:
            max_pos = next_state[0]
        rew+=reward
        episode_data.append((state_disc, action, reward))
        state_disc = next_state_disc

    G_t = 0
    visited_state_actions = set()

    for t in range(len(episode_data) - 1, -1, -1):
        state_t, action_t, reward_t = episode_data[t]

        G_t = reward_t + G * G_t

        state_action_key = (state_t, action_t)
        if state_action_key not in visited_state_actions:
            visited_state_actions.add(state_action_key)

            old_q = Q[state_action_key]
            Q[state_action_key] = old_q + alpha * (G_t - old_q)

with open("Q.pickle", 'wb') as f:
    pickle.dump(Q, f)

env.close()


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
