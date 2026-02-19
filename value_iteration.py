import datetime
import math
import numpy as np
import gymnasium as gym

pos_bins = np.linspace(-1.2, 0.6, 300)
vel_bins = np.linspace(-0.07, 0.07, 300)

FORCE = 0.001
GRAVITY = 0.0025
G = 0.95
actions = [0,1,2]
Theta = 0.1


def continuous_to_discrete(st):

    position, velocity = st

    pos_idx = np.digitize(position, pos_bins) - 1
    vel_idx = np.digitize(velocity, vel_bins) - 1

    pos_idx = min(pos_idx, len(pos_bins) - 2)
    vel_idx = min(vel_idx, len(vel_bins) - 2)

    return pos_bins[pos_idx], vel_bins[vel_idx]


def calc_next_state(p0, vt0, a):
    vt1 = vt0+(a-1)*FORCE - math.cos(3*p0)*GRAVITY
    pt1 = p0+vt1
    return pt1, vt1


def get_next_action(state):
    next_value_candidates = []
    for a in actions:
        n_s_a = transition_matrix[(state[0], state[1], a)]
        next_value_candidates.append(n_s_a[1] + G * initial_vs_matrix[n_s_a[0]])
    next_value = max(next_value_candidates)
    next_action = actions[next_value_candidates.index(next_value)]
    return next_action


initial_vs_matrix = dict({})
transition_matrix = dict({})
for p in pos_bins:
    for v in vel_bins:
        initial_vs_matrix[(p, v)] = 1
        for a in actions:
            p1, v1 = continuous_to_discrete(calc_next_state(p, v, a))
            if p1 >= 0.5:
                transition_matrix[(p, v, a)] = [(p1, v1), 1]
            else:
                transition_matrix[(p, v, a)] = [(p1, v1), -1]
t1 = datetime.datetime.now()
i = 0
while True:
    print(i)
    i += 1
    delta = 0
    for state in initial_vs_matrix.keys():
        next_value_candidates = []
        for a in actions:
            n_s_a = transition_matrix[(state[0], state[1], a)]
            next_value_candidates.append(n_s_a[1] + G * initial_vs_matrix[n_s_a[0]])
        next_value = max(next_value_candidates)
        if delta < abs(initial_vs_matrix[state] - next_value):
            delta = abs(initial_vs_matrix[state] - next_value)
        initial_vs_matrix[state] = next_value
    if delta < Theta:
        break
t2 = datetime.datetime.now()
print(f"time: {(t2-t1).seconds} seconds")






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
    action = get_next_action(continuous_to_discrete(observation))  # Random action for now - real agents will be smarter!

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
