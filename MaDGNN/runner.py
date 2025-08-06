import numpy as np
from itertools import count
import torch
import rl_agents
import models
import statistics
from tqdm import tqdm
import os
import time
from statistics import mean

torch.manual_seed(123)
np.random.seed(123)

class Runner:
    ''' run an agent in an environment '''
    def __init__(self, train_env, test_env, agent, training):
        self.train_env = train_env
        self.test_env = test_env # environment for testing
        self.agent = agent
        self.training = training

    def play_game(self, num_iterations, epsilon, training=True, time_usage=False, one_time=False):
        ''' play the game num_iterations times 
        Arguments:
            time_usage: off if False; True: print average time usage for seed set generation
            one_time: generate the seed set at once without regenerating embeddings
        '''
        if training:
            self.env = self.train_env
        else:
            self.env = self.test_env
        # 准备两个空的列表 c_rewards 和 im_seeds。这些列表可能在后面的代码中被用来存储游戏的结果。
        c_rewards = []
        im_seeds = []
        # 如果 time_usage 参数为 True，它会初始化一个变量 total_time 来存储所有迭代的总时间。
        if time_usage:
            total_time = 0.0 # total time for all iterations on all testing graphs
        # 对于每一个迭代，代码首先检查是否在训练模式（training 为 True）。
        # 如果是，则重置环境，然后在一个循环中，使用代理（agent）从环境中选择一个动作，
        # 然后执行该动作并获得奖励。如果环境返回一个 "done" 信号（通常表示游戏结束），则代码会中断循环并保存此次游戏的路径。
        for iteration in range(num_iterations):
            # handle multiple graphs for evaluation during training
            if training:
                self.env.reset()

                for i in count():
                    state = torch.tensor(self.env.state, dtype=torch.long)
                    action = self.agent.select_action(self.env.graph, state, epsilon, training=training).item()
                    reward, done = self.env.step(action)
                    # this game is over
                    if done:
                        # memorize the trajectory
                        # 将与当前环境有关的信息存储到agent的记忆中。
                        self.agent.memorize(self.env)
                        break
            # 则代码会为环境中的每一个图（graph）生成初始节点嵌入（node embeddings）。这是用于深度漫步（DeepWalk）等图的嵌入方法。
            # 这是可选的，仅当需要打印时间并且图的节点嵌入尚未生成时才进行。
            else:
                # 遍历所有的图
                for g_idx in range(len(self.env.graphs)):
                    # measure time of generating initial embedding if need to print time
                    # this may prevent the initial embedding generation of rl_agent side:
                    #   the number of deep walk training iterations
                    # 这个条件语句检查是否需要测量时间（由time_usage决定）
                    # 以及当前的图是否尚未生成其初始节点嵌入（由id(self.env.graphs[g_idx]) not in self.agent.graph_node_embed决定）。
                    if time_usage and (id(self.env.graphs[g_idx]) not in self.agent.graph_node_embed):
                        start_time = time.time()
                        # 调用一个函数来生成初始节点嵌入，并将其存储在agent的属性中。
                        # 这里为什么是30来着，忘记了
                        self.agent.graph_node_embed[id(self.env.graphs[g_idx])] = models.get_init_node_embed(self.env.graphs[g_idx], 0, self.agent.device) # epochs for initial embedding
                        print(f'Time of generating initial embedding for {self.env.graphs[g_idx].path_graph}: {time.time()-start_time:.2f} seconds')
                    # 对于每一个图，代码计算奖励的时间，并将其减去以获得实际的奖励。
                    # 如果不要求计算奖励的时间，time_reward 变量将设置为 None。
                    if time_usage:
                        start_time = time.time()
                        time_reward = [0.0] # time of calculating reward, needs to be subtracted
                    else:
                        time_reward = None
                    # 重置环境以进行新一轮的交互。
                    self.env.reset(g_idx, training=training)

                    # 如果为一次性选取
                    # 创建一个PyTorch张量来存储环境的当前状态（state）。
                    # 使用代理（agent）在当前状态和给定的epsilon值下选择一个动作（actions）。
                    # 将选择的动作添加到im_seeds列表中。
                    # 如果time_usage为True，则计算并添加总时间到total_time变量。
                    # 计算并添加最终奖励（final_reward）到c_rewards列表中。
                    if one_time:
                        state = torch.tensor(self.env.state, dtype=torch.long)
                        # 一次性选择budget个节点
                        actions = self.agent.select_action(self.env.graph, state, epsilon, training=training, budget=self.env.budget).tolist()

                        # no sort of actions selected
                        # 将选择的动作加入到im_seeds列表中
                        im_seeds.append(actions)
                        if time_usage:
                            total_time += time.time() - start_time
                        # 调用compute_reward方法计算动作的奖励，并加入到c_rewards中
                        final_reward = self.env.compute_reward(actions)
                        c_rewards.append(final_reward)

                    # 如果不是一次性选择
                    # 创建一个PyTorch张量来存储环境的当前状态（state）。
                    # 使用代理（agent）在当前状态和给定的epsilon值下选择一个动作（action）。
                    # 执行所选的动作并获得奖励和done信号。
                    # 如果done信号为True，则将环境在此次迭代中选择的动作添加到im_seeds列表中，并将最终奖励添加到c_rewards列表中，然后跳出循环。
                    else:
                        for i in count():
                            state = torch.tensor(self.env.state, dtype=torch.long)
                            action = self.agent.select_action(self.env.graph, state, epsilon, training=training).item()
                            # 这里的reward为什么没用compute_reward****************
                            # 获取动作的奖励和游戏是否结束的信息
                            final_reward, done = self.env.step(action, time_reward)
                            # this game is over
                            if done:
                                # no sort of action selected
                                im_seeds.append(self.env.actions)
                                c_rewards.append(final_reward)
                                break
                            # 如果没有done，则进行下一次循环
                        if time_usage:
                            total_time += time.time() - start_time - time_reward[0]
        if time_usage:
            # 打印每次迭代的总时间使用情况。
            print(f'Seed set generation per iteration time usage is: {total_time/num_iterations:.2f} seconds')
            print(f'Seed set total time usage is: {total_time:.2f} seconds')
        # 返回奖励列表和种子选择动作列表
        return c_rewards, im_seeds


    def train(self, num_epoch, model_file, result_file):
        ''' let agent act and learn from the environment '''
        # pretrain
        tqdm.write('Pretraining:')
        # 开始训练之前，代理首先进行预训练，这是通过调用 self.play_game(1000, 1.0) 来完成的。
        # 1000代表num_iterations,1.0代表ε
        self.play_game(1000, 1.0)
        # 在此代码中，eps_start 和 eps_end 分别定义了 epsilon 的起始和结束值，eps_step 定义了 epsilon 逐渐降低的步数。
        # 在训练过程中，代理选择随机动作的概率会随着训练的进行而逐渐降低。
        eps_start = 1.0
        eps_end = 0.05
        eps_step = 10000.0
        # train
        tqdm.write('Starting fitting:')
        progress_fitting = tqdm(total=num_epoch)
        # 执行了多轮训练，每轮训练中代理会与环境进行交互并从中学习。每轮训练都会根据当前的 epsilon 值来决定是否采取随机动作。
        for epoch in range(num_epoch):
            # 代理刚开始训练时，它可能会选择更多的探索策略（高eps），但随着训练的进行，它可能会更加偏向于利用已经学习的策略（低eps）。
            # epsilon降低策略
            eps = eps_end + max(0., (eps_start - eps_end) * (eps_step - epoch) / eps_step)
            # 每隔10次会进行一次测试
            if epoch % 10 == 0:
                self.play_game(10, eps)
            # 并将结果输出
            if epoch % 10 == 0:
                # test
                rewards, seeds = self.play_game(1, 0.0, training=False)
                #输出进度+种子选择+奖励
                tqdm.write(f'{epoch}/{num_epoch}: ({str(seeds[0])[1:-1]}) | {rewards[0]}')                
            #10的倍数，则保存模型
            if epoch % 10 == 0:
                # save model
                self.agent.save_model(model_file + str(epoch))
            #如果是100的倍数，则更新target net
            # if epoch % 100 == 0:
            #     self.agent.update_target_net()
            self.agent.soft_update()
            #
            # # train the model
            # #是实际进行模型训练的地方
            self.agent.fit()

            progress_fitting.update(1)

        # show test results after training
        # 在完成所有训练轮次后，进行一次最后的测试游戏，并记录奖励和种子。
        rewards, seeds = self.play_game(1, 0.0, training=False)
        tqdm.write(f'{num_epoch}/{num_epoch}: ({str(seeds[0])[1:-1]}) | {rewards[0]}')

        self.agent.save_model(model_file)


    def test(self, num_trials=1):
        ''' let agent act in the environment
            num_trials: may need multiple trials to get average
        '''
        # 调用 play_game 方法两次，一次是 one_time=True（这意味着在游戏中只生成一次种子），另一次是 one_time=False（这意味着在游戏中每次动作后都生成种子）。
        # 每次生成种子，都会进行 num_trials 次试验。

        print('Generate seeds at one time:', flush=True)
        # 返回了所有游戏的奖励值和种子节点
        all_rewards, all_seeds = self.play_game(num_trials, 0.1, False, time_usage = True, one_time = True)
        # 打印每次试验的奖励和种子。如果环境中有多个图形，则在每个打印的消息之间添加一个新行，以便更清晰地分隔它们。
        print(f'Number of trials: {num_trials}')
        print(f'Graph path: {", ".join(g.path_graph for g in self.env.graphs)}')
        # 遍历了所有奖励值和种子节点并打印
        cnt = 0
        for a_r, a_s in zip(all_rewards, all_seeds):
            print(f'Seeds: {a_s} | Reward: {a_r}')
            if len(self.env.graphs) > 1:
                cnt += 1
                if cnt == len(self.env.graphs):
                    print('')
                    cnt = 0
        # 逐个生成种子节点部分
        # print('Generate seed one by one:', flush=True)
        # # 这里的one time变成False了
        # # 剩余部分同上
        # all_rewards, all_seeds = self.play_game(num_trials, 0.0, False, time_usage = True, one_time = False)
        # print(f'Number of trials: {num_trials}')
        # print(f'Graph path: {", ".join(g.path_graph for g in self.env.graphs)}')
        # cnt = 0
        # for a_r, a_s in zip(all_rewards, all_seeds):
        #     print(f'Seeds: {a_s} | Reward: {a_r}')
        #     if len(self.env.graphs) > 1:
        #         cnt += 1
        #         if cnt == len(self.env.graphs):
        #             print('')
        #             cnt = 0
