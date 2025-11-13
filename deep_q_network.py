#!/usr/bin/env python
from __future__ import print_function

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import cv2
import sys
sys.path.append("game/")
import wrapped_flappy_bird as game
import random
import numpy as np
from collections import deque
import time
import warnings
import pygame

warnings.filterwarnings("ignore", category=UserWarning)

GAME = 'bird'
ACTIONS = 2
GAMMA = 0.99
OBSERVE = 100000.
EXPLORE = 2000000.
FINAL_EPSILON = 0.0001
INITIAL_EPSILON = 0.0001
REPLAY_MEMORY = 50000
BATCH = 32
FRAME_PER_ACTION = 1


def weight_variable(shape):
    initial = tf.truncated_normal(shape, stddev=0.01)
    return tf.Variable(initial)


def bias_variable(shape):
    initial = tf.constant(0.01, shape=shape)
    return tf.Variable(initial)


def conv2d(x, W, stride):
    return tf.nn.conv2d(x, W, strides=[1, stride, stride, 1], padding="SAME")


def max_pool_2x2(x):
    return tf.nn.max_pool(x, ksize=[1, 2, 2, 1],
                          strides=[1, 2, 2, 1], padding="SAME")


def createNetwork():
    W_conv1 = weight_variable([8, 8, 4, 32])
    b_conv1 = bias_variable([32])

    W_conv2 = weight_variable([4, 4, 32, 64])
    b_conv2 = bias_variable([64])

    W_conv3 = weight_variable([3, 3, 64, 64])
    b_conv3 = bias_variable([64])

    W_fc1 = weight_variable([1600, 512])
    b_fc1 = bias_variable([512])

    W_fc2 = weight_variable([512, ACTIONS])
    b_fc2 = bias_variable([ACTIONS])

    s = tf.placeholder("float", [None, 80, 80, 4])

    h_conv1 = tf.nn.relu(conv2d(s, W_conv1, 4) + b_conv1)
    h_pool1 = max_pool_2x2(h_conv1)
    h_conv2 = tf.nn.relu(conv2d(h_pool1, W_conv2, 2) + b_conv2)
    h_conv3 = tf.nn.relu(conv2d(h_conv2, W_conv3, 1) + b_conv3)

    h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])
    h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)
    readout = tf.matmul(h_fc1, W_fc2) + b_fc2

    return s, readout, h_fc1


def preprocess(image):
    """Convert game frame (H,W,3) to 80x80 grayscale binary image."""
    img = cv2.cvtColor(cv2.resize(image, (80, 80)), cv2.COLOR_BGR2GRAY)
    _, img = cv2.threshold(img, 1, 255, cv2.THRESH_BINARY)
    return img


def trainNetwork(s, readout, h_fc1, sess):
    # placeholders and training op
    a = tf.placeholder("float", [None, ACTIONS])
    y = tf.placeholder("float", [None])
    readout_action = tf.reduce_sum(tf.multiply(readout, a), reduction_indices=1)
    cost = tf.reduce_mean(tf.square(y - readout_action))
    train_step = tf.train.AdamOptimizer(1e-6).minimize(cost)

    # initialize game and memory
    game_state = game.GameState()
    D = deque()

    saver = tf.train.Saver()
    sess.run(tf.initialize_all_variables())

    checkpoint = tf.train.get_checkpoint_state("saved_networks")
    if checkpoint and checkpoint.model_checkpoint_path:
        saver.restore(sess, checkpoint.model_checkpoint_path)
        print("Successfully loaded:", checkpoint.model_checkpoint_path)
    else:
        print("Could not find old network weights")

    # time input from user
    print("\n--- GAME DURATION SETUP ---")
    print("1. Seconds\n2. Minutes\n3. Hours")
    unit = int(input("Enter time unit (1/2/3): "))
    value = float(input("Enter duration: "))
    total_time = value * 60 if unit == 2 else value * 3600 if unit == 3 else value
    print(f"\nGame will run for {total_time} seconds...\n")
    start_time = time.time()

    # initial state
    do_nothing = np.zeros(ACTIONS)
    do_nothing[0] = 1
    x_t, _, terminal = game_state.frame_step(do_nothing)
    x_t = preprocess(x_t)
    s_t = np.stack((x_t, x_t, x_t, x_t), axis=2)

    epsilon = INITIAL_EPSILON
    t = 0
    episode = 1
    episode_reward = 0.0
    cumulative_reward = 0.0

    pygame_font = pygame.font.SysFont("Arial", 22, bold=True)

    # main loop
    while True:
        if time.time() - start_time >= total_time:
            print(f"\n✅ Training/Game stopped after {total_time} seconds.\n")
            break

        # choose action
        readout_t = readout.eval(feed_dict={s: [s_t]})[0]
        a_t = np.zeros([ACTIONS])
        if t % FRAME_PER_ACTION == 0:
            if random.random() <= epsilon:
                action_index = random.randrange(ACTIONS)
                a_t[action_index] = 1
            else:
                action_index = np.argmax(readout_t)
                a_t[action_index] = 1
        else:
            a_t[0] = 1

        # epsilon annealing
        if epsilon > FINAL_EPSILON and t > OBSERVE:
            epsilon -= (INITIAL_EPSILON - FINAL_EPSILON) / EXPLORE

        # step in game
        x_t1_colored, r_t, terminal = game_state.frame_step(a_t)

        # update rewards & counters
        episode_reward += r_t
        cumulative_reward += r_t

        # preprocess and store transition
        x_t1 = preprocess(x_t1_colored)
        x_t1 = np.reshape(x_t1, (80, 80, 1))
        s_t1 = np.append(x_t1, s_t[:, :, :3], axis=2)

        D.append((s_t, a_t, r_t, s_t1, terminal))
        if len(D) > REPLAY_MEMORY:
            D.popleft()

        # train from minibatch
        if t > OBSERVE and len(D) >= BATCH:
            minibatch = random.sample(D, BATCH)
            s_j_batch = [d[0] for d in minibatch]
            a_batch = [d[1] for d in minibatch]
            r_batch = [d[2] for d in minibatch]
            s_j1_batch = [d[3] for d in minibatch]
            readout_j1_batch = readout.eval(feed_dict={s: s_j1_batch})
            y_batch = []
            for i in range(len(minibatch)):
                term = minibatch[i][4]
                if term:
                    y_batch.append(r_batch[i])
                else:
                    y_batch.append(r_batch[i] + GAMMA * np.max(readout_j1_batch[i]))
            train_step.run(feed_dict={y: y_batch, a: a_batch, s: s_j_batch})

        # update state and counters
        s_t = s_t1
        t += 1

        if terminal:
            # when the bird crashes, wrapped_flappy_bird resets automatically
            print(f"🕹 Episode {episode} finished | Reward: {episode_reward:.2f} | Total Reward: {cumulative_reward:.2f}")
            episode += 1
            episode_reward = 0.0
            do_nothing = np.zeros(ACTIONS)
            do_nothing[0] = 1
            x_t, _, terminal = game_state.frame_step(do_nothing)
            x_t = preprocess(x_t)
            s_t = np.stack((x_t, x_t, x_t, x_t), axis=2)

    # Show final cumulative reward and total crashes inside pygame window
    total_crashes = getattr(game_state, "crash_count", 0)
    show_final_screen(cumulative_reward, total_crashes, pygame_font)
    print("🎮 Game session complete. Exiting...")


def show_final_screen(total_reward, total_crashes, font):
    """Draw final stats in the same pygame window and wait for user keypress."""
    screen = pygame.display.get_surface()
    if screen is None:
        print(f"TOTAL CUMULATIVE REWARD: {total_reward:.2f}")
        print(f"TOTAL CRASHES: {total_crashes}")
        return

    screen.fill((0, 0, 0))
    text1 = font.render(f"TOTAL CUMULATIVE REWARD: {total_reward:.2f}", True, (255, 255, 0))
    text2 = font.render(f"TOTAL CRASHES: {total_crashes}", True, (255, 100, 100))

    width, height = screen.get_size()
    rect1 = text1.get_rect(center=(width // 2, height // 2 - 20))
    rect2 = text2.get_rect(center=(width // 2, height // 2 + 20))

    screen.blit(text1, rect1)
    screen.blit(text2, rect2)
    pygame.display.update()

    print(f"\nTOTAL CUMULATIVE REWARD: {total_reward:.2f}")
    print(f"TOTAL CRASHES: {total_crashes}")

    # Wait until user presses a key or mouse
    while True:
        for event in pygame.event.get():
            if event.type in [pygame.KEYDOWN, pygame.QUIT, pygame.MOUSEBUTTONDOWN]:
                return
        time.sleep(0.05)


def playGame():
    sess = tf.InteractiveSession()
    s, readout, h_fc1 = createNetwork()
    trainNetwork(s, readout, h_fc1, sess)


def main():
    playGame()


if __name__ == "__main__":
    main()
