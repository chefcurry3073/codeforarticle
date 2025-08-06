import numpy as np
import statistics
from multiprocessing import Pool
import random
import time
import utils.graph_utils as graph_utils

random.seed(123)
np.random.seed(123)

# 度
class Environment:
    ''' environment that the agents run in '''
    def __init__(self, name, graphs, budget, method='RR', use_cache=False, training=True):
        '''
            method: 'RR' or 'MC'
            use_cache: use cache to speed up
        '''
        # sampled set of graphs
        self.name = name
        self.graphs = graphs
        # IM
        self.budget = budget
        self.method = method
        # useful only if run on the same graph multiple times
        self.use_cache = use_cache
        if self.use_cache:
            if self.method == 'MC':
                # this may be not needed by cached RR
                # not used for RR
                self.influences = {} # cache source set to influence value mapping
            elif self.method == 'RR':
                self.RRs_dict = {}
        self.training = training # whether in training mode or testing mode
    #这只是一个占位符，实际应用中需要重新写
    def reset_graphs(self, num_graphs=10):
        # generate new graph
        raise NotImplementedError()
    # 用于重置或重新初始化一个 Environment 类的实例的状态
    def reset(self, idx=None, training=True):
        ''' restart '''
        if idx is None:
            self.graph = random.choice(self.graphs)
        else:
            self.graph = self.graphs[idx]
        self.state = [0 for _ in range(self.graph.num_nodes)]
        # IM
        # 前一次影响力得分：重置为 0。
        self.prev_inf = 0 # previous influence score
        # store RR sets in case there are more than one graph
        # 如果启用了缓存（self.use_cache 为 True），并且计算方法为 'RR'，
        # 那么就从这个图的缓存中获取 'RR' 集合。否则，会为这个图创建一个新的 'RR' 集合。
        if self.use_cache and self.method == 'RR':
            self.RRs = self.RRs_dict.setdefault(id(self.graph), [])
        # 重置用于存储状态、动作、奖励的列表：self.states、self.actions、self.rewards。
        self.states = []
        self.actions = []
        self.rewards = []
        self.training = training
    # 计算并返回影响力传播的值
    def compute_reward(self, S):
        num_process = 5 # number of parallel processes
        num_trial = 10000 # number of trials
        # fetch influence value
        need_compute = True
        # 判断是否需要计算影响力值。如果启用了缓存 (use_cache 为 True) 并且计算方法是 'MC'（马尔科夫链），
        # 那么会检查是否已经计算过当前状态的影响力值。如果已经计算过，就不需要重新计算。
        if self.use_cache and self.method == 'MC':
            S_str = f"{id(self.graph)}.{','.join(map(str, sorted(S)))}"
            need_compute = S_str not in self.influences

        if need_compute:
            if self.method == 'MC':
                with Pool(num_process) as p:
                    # graph_utils.workerMC函数是用来计算影响力的，函数定义在graph_utils.py文件中
                    es_inf = statistics.mean(p.map(graph_utils.workerMC, 
                        [[self.graph, S, int(num_trial / num_process)] for _ in range(num_process)]))
            elif self.method == 'RR':
                if self.use_cache:
                    # cached without incremental
                    # graph_utils.computeRR函数是用来计算影响力的，函数定义在graph_utils.py文件中
                    es_inf = graph_utils.computeRR(self.graph, S, num_trial, cache=self.RRs)
                else:
                    es_inf = graph_utils.computeRR(self.graph, S, num_trial)
            else:
                raise NotImplementedError(f'{self.method}')

            if self.use_cache and self.method == 'MC':
                self.influences[S_str] = es_inf
        # 如果不需要计算，则会从self.influences字典中获取之前计算的影响力值
        else:
            es_inf = self.influences[S_str]
        # *********奖励是当前影响力值与前一次影响力值的差值。*********
        reward = es_inf - self.prev_inf
        # 更新前一次影响力值，并将其存储在 self.prev_inf 中
        self.prev_inf = es_inf
        # store reward
        # 将奖励添加到 self.rewards 列表中
        self.rewards.append(reward)
        # Q
        return reward

    def step(self, node, time_reward=None):
        ''' change state and get reward '''
        # node has already been selected
        # 首先确定节点是否已经被选择，如果是则直接返回，不做任何改变
        if self.state[node] == 1:
            return
        # store state and action
        #  分别将当前状态和所选择的动作存储在 self.states 和 self.actions 列表中。
        # 这两个属性是用来记录整个动作序列的
        self.states.append(self.state.copy())
        self.actions.append(node)
        # 接着将节点设置为已选择状态，就是设置为1
        # update state
        self.state[node] = 1
        # calculate reward
        if self.name != 'IM':
            raise NotImplementedError(f'Environment {self.name}')
        #  将存储的动作列表赋值给变量 S。
        S = self.actions
        # whether game is over, budget is reached
        # 检查动作列表的长度是否大于等于预算（即是否已经完成了所有的动作）。如果是，则将 done 设置为 True，表示游戏结束。
        done = len(S) >= self.budget
        # 下面的代码块用于计算奖励。如果处于训练模式（self.training 为 True），则调用 compute_reward 方法计算奖励。
        # 如果游戏结束（即 done 为 True），并且提供了 time_reward 参数，则测量计算奖励所需的时间。如果游戏未结束，则奖励为None
        if self.training:
            reward = self.compute_reward(S)
        else:
            if done:
                if time_reward is not None:
                    start_time = time.time()
                reward = self.compute_reward(S)
                if time_reward is not None:
                    time_reward[0] = time.time() - start_time
            else:
                reward = None

        return (reward, done)
