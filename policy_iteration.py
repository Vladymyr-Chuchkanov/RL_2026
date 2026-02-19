import datetime
import math
import numpy as np
import gymnasium as gym
import copy

pos_bins = np.linspace(-1.2, 0.6, 300)
vel_bins = np.linspace(-0.07, 0.07, 300)

FORCE = 0.001
GRAVITY = 0.0025
G = 0.95
actions = [0, 1, 2]
Theta = 0.1

transition_matrix = dict({})
policy = dict({})
V_pi = dict({})
policy_iteration = 0

def continuous_to_discrete(st):
    position, velocity = st

    pos_idx = np.digitize(position, pos_bins) - 1
    vel_idx = np.digitize(velocity, vel_bins) - 1

    pos_idx = min(pos_idx, len(pos_bins) - 2)
    vel_idx = min(vel_idx, len(vel_bins) - 2)

    return pos_bins[pos_idx], vel_bins[vel_idx]


def calc_next_state(p0, vt0, a):
    vt1 = vt0 + (a - 1) * FORCE - math.cos(3 * p0) * GRAVITY
    pt1 = p0 + vt1
    return pt1, vt1


for p in pos_bins:
    for v in vel_bins:
        policy[(p, v)] = np.random.choice(actions)
        V_pi[(p, v)] = 1
        for a in actions:
            p1, v1 = continuous_to_discrete(calc_next_state(p, v, a))
            if p1 >= 0.5:
                transition_matrix[(p, v, a)] = [(p1, v1), 1]
            else:
                transition_matrix[(p, v, a)] = [(p1, v1), -1]

t1 = datetime.datetime.now()
while True:
    print(policy_iteration)
    eval_iter = 0
    while True:
        delta = 0
        for state in V_pi.keys():
            v_old = V_pi[state]

            a = policy[state]

            next_state, reward = transition_matrix[(state[0], state[1], a)]

            V_pi[state] = reward + G * V_pi[next_state]

            delta = max(delta, abs(v_old - V_pi[state]))

        eval_iter += 1
        if delta < Theta:
            break
    print(f"iterations number per policy {eval_iter} ")

    policy_stable = True

    for state in policy.keys():
        old_action = policy[state]

        best_action = None
        best_value = -float('inf')

        for a in actions:
            next_state, reward = transition_matrix[(state[0], state[1], a)]
            action_value = reward + G * V_pi[next_state]

            if action_value > best_value:
                best_value = action_value
                best_action = a

        policy[state] = best_action

        if old_action != best_action:
            policy_stable = False

    policy_iteration += 1

    if policy_stable:
        break
t2 = datetime.datetime.now()
print(f"time: {(t2-t1).seconds} seconds")

def get_action_from_policy(st):
    state_pos, state_vel = st
    p_disc, v_disc = continuous_to_discrete((state_pos, state_vel))
    return policy[(p_disc, v_disc)]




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
    action = get_action_from_policy(observation)  # Random action for now - real agents will be smarter!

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
