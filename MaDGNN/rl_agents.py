import random
import time
import os
from collections import namedtuple, deque
import numpy as np
import models
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_max
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
random.seed(123)
torch.manual_seed(123)
np.random.seed(123)
entropy_tau = 0.1
class DQAgent:
    ''' deep Q agent '''
    def __init__(self, args):
        '''
        lr: learning rate
        n_step: (s_t-n,a_t-n,r,s_t)
        '''
        self.model_name = args.model
        self.gamma = 0.99 # discount factor of future rewards
        self.n_step = args.n_step # num of steps to accumulate rewards

        self.training = not(args.test)
        self.T = args.T

        self.memory = ReplayMemory(args.memory_size)
        self.batch_size = args.bs # batch size for experience replay

        self.double_dqn = args.double_dqn
        self.device = args.device
        self.alpha = 0.9
        self.node_dim = 2
        self.edge_dim = 4
        self.reg_hidden = args.reg_hidden
        self.embed_dim = args.embed_dim
        # store node embeddings of each graph, avoid multiprocess copy
        self.graph_node_embed = {}

        self.TAU = 0.01
        # model and graph input
        if self.model_name == 'S2V_DUEL':
            self.model = models.S2V_DUEL(reg_hidden=self.reg_hidden, embed_dim=self.embed_dim, node_dim=2, edge_dim=4,
                T=self.T, w_scale=0.01, avg=False).to(self.device)
            # double dqn
            # 定义一个目标模型self.target，它与当前的模型结构相同。
            # 使用当前模型的参数来初始化目标模型。
            # 将目标模型设置为评估模式（可能是因为某些层如dropout或batch normalization在训练和评估时应有不同的行为）。
            if self.training and self.double_dqn:
                self.target = models.S2V_DUEL(reg_hidden=self.reg_hidden, embed_dim=self.embed_dim, node_dim=2, 
                    edge_dim=4, T=self.T, w_scale=0.01, avg=False).to(self.device)
                self.target.load_state_dict(self.model.state_dict())
                self.target.eval()
            # graph input
            # 设置setup_graph_input方法为setup_graph_input_s2v方法。这可能是为了设置输入图的数据结构或格式。
            self.setup_graph_input = self.setup_graph_input_s2v

        elif self.model_name == 'S2V_DQN':
            self.model = models.S2V_DQN(reg_hidden=self.reg_hidden, embed_dim=self.embed_dim, node_dim=2, edge_dim=4,
                T=self.T, w_scale=0.01, avg=False).to(self.device)
            # double dqn
            if self.training and self.double_dqn:
                self.target = models.S2V_DQN(reg_hidden=self.reg_hidden, embed_dim=self.embed_dim, node_dim=2, 
                    edge_dim=4, T=self.T, w_scale=0.01, avg=False).to(self.device)
                self.target.load_state_dict(self.model.state_dict())
                self.target.eval()
            # graph input
            self.setup_graph_input = self.setup_graph_input_s2v

        elif self.model_name == 'Tripling':
            self.model = models.Tripling(embed_dim=self.embed_dim, sgate_l1_dim=128, tgate_l1_dim=128, T=3, 
                hidden_dims=[50, 50, 50], w_scale=0.01).to(self.device)
            # double dqn
            if self.training and self.double_dqn:
                self.target = models.Tripling(embed_dim=self.embed_dim, sgate_l1_dim=128, tgate_l1_dim=128, T=3,
                    hidden_dims=[50, 50, 50], w_scale=0.01).to(self.device)
                self.target.load_state_dict(self.model.state_dict())
                self.target.eval()
            # graph input
            self.setup_graph_input = self.setup_graph_input_tripling

        else:
            raise NotImplementedError(f'RL Model {self.model_name}')

        self.criterion = torch.nn.MSELoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        # 如果不在训练阶段，而是处于评估或测试阶段，那么从当前目录加载预训练的模型权重并设置模型为评估模式。
        if not self.training:
            # load pretrained model for testing
            cwd = os.getcwd()
            self.model.load_state_dict(torch.load(os.path.join(cwd, args.model_file)))
            self.model.eval()

    def reset(self):
        ''' restart path '''
        pass

    @torch.no_grad()
    def setup_graph_input_s2v(self, graphs, states, actions=None):
        # 从给定的图结构数据中创建一个批处理的数据加载器，并可能对动作数据进行一些调整。
        ''' create a batch data loader from a batch of
                states, # pred all
                states, actions, # pred
                node features (states), edge features
            return a batch from the data loader
        '''
        # 计算图的数量
        sample_size = len(graphs)
        data = []
        for i in range(sample_size):
            # 对每个图，创建一个大小为节点数的二维张量，用于存储节点特征。
            # 节点特征的维度是node_dim，并且初始化全为1
            x = torch.ones(graphs[i].num_nodes, self.node_dim)
            # 将选定的节点特征设为0
            x[:, 1] = 1 - states[i] # selected node feature set 0
            # 创建二维张量，用于存储边的索引
            edge_index = torch.tensor(graphs[i].from_to_edges(), dtype=torch.long).t().contiguous()
            # 用于存储边的特征
            edge_attr = torch.ones(graphs[i].num_edges, self.edge_dim)
            # 将边的权重设置为图的权重
            edge_attr[:, 1] = torch.tensor([p[-1] for p in graphs[i].from_to_edges_weight()], dtype=torch.float)
            # 将边的起点特征设置为状态的起点特征
            edge_attr[:, 0] = states[i][edge_index[0]]
            # 将边的终点特征设置为状态的终点特征的绝对值
            edge_attr[:, 2] = torch.abs(states[i][edge_index[0]] - states[i][edge_index[1]])
            # 复制动作列表的动作
            y = actions[i].clone() if actions is not None else None
            # 创建一个data对象，包括边的索引，边的权重起点终点特征，还有动作列表
            data.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y))
            # 将data列表中的Data对象转换为批处理数据集，batch_size设置为sample_size，表示每个批次中的样本数量与图的数量相同
        loader = DataLoader(data, batch_size=sample_size, shuffle=False,num_workers=0)
        for batch in loader:
            # adjust y if applicable
            if actions is not None:
                # 用于存储已处理的节点数量
                total_num = 0
                # 对于每个图
                for i in range(1, sample_size):
                    # 将已处理的节点数量更新为当前已处理的节点数量加上当前图的节点数量
                    total_num += batch[i - 1].num_nodes
                    # 将当前图的y值更新为当前图的y值加上已处理的节点数量
                    batch[i].y += total_num
            # 将批次数据集移动到设备上（CPU or GPU）并返回
            return batch.to(self.device)


    def setup_graph_input_tripling(self, graphs, states, actions=None):
        # 与上面的函数用途一样：从给定的图结构数据中创建一个批处理的数据加载器，并可能对动作数据进行一些调整。
        ''' create a batch data loader from a batch of
                states, # pred all
                states, actions, # pred
                node features (states), edge features
            return a batch from the data loader
        '''
        sample_size = len(graphs)
        data = []
        for i in range(sample_size):
            # initialize node embedding if not
            # 初始化节点嵌入
            # 如果图的id不在已经计算的图的节点嵌入中
            if id(graphs[i]) not in self.graph_node_embed:
                # 使用函数计算图的节点嵌入，并将结果存储
                self.graph_node_embed[id(graphs[i])] = models.get_init_node_embed(graphs[i], 30, self.device) # epochs for initial embedding
            # 进入无梯度环境，以便在下面的计算中不会跟踪梯度
            with torch.no_grad():
                # copy node embedding as node feature
                # 从字典中获取图的节点嵌入，并将其分离和克隆为新的节点特征张量
                x = self.graph_node_embed[id(graphs[i])].detach().clone()
                # 将节点特征张量与状态张量拼接，使节点特征张量的维度增加1
                x = torch.cat((x, states[i].detach().clone().unsqueeze(dim=1)), dim=-1)
                # 二维张量，存储边的索引
                edge_index = torch.tensor(graphs[i].from_to_edges(), dtype=torch.long).t().contiguous()
                # 一维张量，存储边的权重，边的权重取自图的权重。
                # use edge weight
                edge_weight = torch.tensor([p[-1] for p in graphs[i].from_to_edges_weight()], dtype=torch.float)
                # 复制动作列表的动作
                y = actions[i].detach().clone() if actions is not None else None
                # 创建data对象，并添加进去
                data.append(Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y))

        with torch.no_grad():
            # 与上一个函数一样
            loader = DataLoader(data, pin_memory=True, num_workers=0, batch_size=sample_size, shuffle=False)
            for batch in loader:
                # adjust y if applicable
                if actions is not None:
                    # 一样
                    total_num = 0
                    # 一样
                    for i in range(1, sample_size):
                        total_num += batch[i - 1].num_nodes
                        batch[i].y += total_num
                return batch.to(self.device)


    @torch.no_grad()
    def setup_graph_pred(self, graphs, states, actions):
        ''' create a batch data loader from a batch of
                states, actions, 
                node features (states), edge features
            return a batch from the data loader
        '''
        sample_size = len(states)
        data = []
        for i in range(sample_size):
            x = torch.ones(graphs[i].num_nodes, self.node_dim)
            x[:, 1] = 1 - states[i] # selected node feature set 0
            edge_index = torch.tensor(graphs[i].from_to_edges(), dtype=torch.long).t().contiguous()
            edge_attr = torch.ones(graphs[i].num_edges, self.edge_dim)
            edge_attr[:, 1] = torch.tensor([p[-1] for p in graphs[i].from_to_edges_weight()], dtype=torch.float)
            edge_attr[:, 0] = states[i][edge_index[0]]
            edge_attr[:, 2] = torch.abs(states[i][edge_index[0]] - states[i][edge_index[1]])

            y = actions[i].clone()

            data.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y))

        loader = DataLoader(data, batch_size=sample_size, shuffle=False,num_workers=0)
        for batch in loader:
            # adjust y
            total_num = torch.tensor([0], dtype=torch.long)
            for i in range(1, sample_size):
                total_num.add_(batch[i - 1].num_nodes)
                batch[i].y = torch.add(batch[i].y, total_num)
            return batch.to(self.device)

    @torch.no_grad()
    def setup_graph_pred_all(self, graph, state):
        ''' create a batch data loader from 
                state,
                node features (state), edge features
            return a batch from the data loader
        '''
        # node features
        x = torch.ones(graph.num_nodes, self.node_dim)
        x[:, 1] = 1 - state # selected node feature set 0
        # from to edges
        edge_index = torch.tensor(graph.from_to_edges(), dtype=torch.long).t().contiguous()
        # edge features
        edge_attr = torch.ones(graph.num_edges, self.edge_dim)
        edge_attr[:, 1] = torch.tensor([p[-1] for p in graph.from_to_edges_weight()], dtype=torch.float)
        edge_attr[:, 0] = state[edge_index[0]]
        edge_attr[:, 2] = torch.abs(state[edge_index[0]] - state[edge_index[1]])
        # creat mini-batch loader
        data = [Data(x=x, edge_index=edge_index, edge_attr=edge_attr)]
        loader = DataLoader(data, batch_size=1, shuffle=False,num_workers=0)
        for batch in loader:
            return batch.to(self.device)
    # 基于当前的状态和ε-greedy策略来决定下一步应该做什么。
    # 如果不在训练模式或没有预算限制，它会选择具有最大动作值的动作；否则，它会基于模型预测和ε-greedy策略来选择一个动作
    import random
    import torch

    def select_action(self, graph, state, epsilon, training=True, budget=None):
        """
        ε‐greedy 一次性选出 budget 个种子（one_time=True 场景）。
        随机分支时：从 greedy top‐K 中随机挑 1 个位置，把它替换成一个随机剩余节点，
        以此保证“集合内容”会发生一个节点的变化，而不仅仅是打乱顺序。
        """
        # ---- 1) 计算全图 Q 值 ----
        graph_input = self.setup_graph_input([graph], state.unsqueeze(0))
        with torch.no_grad():
            q_values = self.model(graph_input).squeeze(dim=1)  # shape=(num_nodes,)

        # 把已选节点的 Q 值置得很小，避免被再次选中
        q_values[state.nonzero()] = -1e5

        # 如果没有 budget（即只选 1 个节点），退化成单节点 ε‐greedy
        if budget is None:
            available = (state == 0).nonzero().view(-1)
            if epsilon > random.random():
                # 随机选择一个未激活节点
                return available[torch.randint(len(available), (1,))]
            else:
                # 取 Q 值最大的节点
                return torch.argmax(q_values, dim=0).unsqueeze(0)

        # ---- 2) 对于 one_time=True（一次性要选出 budget 个节点） ----
        # 先按 greedy 拿出 top‐K
        topk = torch.topk(q_values, budget)[1]  # shape=(budget,)

        # 80%~99% 情况下（random.random() >= epsilon）用纯 greedy 结果
        if random.random() >= epsilon:
            return topk

        # ---- 3) 随机分支：只在 top‐K 里替换一个节点 ----
        topk_list = topk.tolist()

        # 找出“剩余可选节点”（即不在 topk_list 中，且当前 state==0）
        all_avail = (state == 0).nonzero().view(-1).tolist()
        # 过滤掉已经在 topk_list 里的节点
        outside = [node for node in all_avail if node not in topk_list]

        # 如果 outside 也至少有 1 个节点，就进行替换；否则只能退化为“打乱顺序”
        if len(outside) > 0:
            # ① 随机挑选一个要被替换出局的 top‐K 位置
            idx_out = random.randrange(len(topk_list))
            # ② 从 outside 里随机拿一个节点进来
            new_node = random.choice(outside)
            # 替换
            topk_list[idx_out] = new_node
        else:
            # 万一 outside 为空（节点数非常少），就退化成仅打乱顺序
            random.shuffle(topk_list)

        return torch.tensor(topk_list, dtype=torch.long)

    def memorize(self, env):
        '''n step for stability'''
        # access state list, reward list and action list from env
        # to add to n step replay memory
        sum_rewards = [0.0]
        # 首先通过env.rewards获取环境中的奖励列表
        for reward in reversed(env.rewards):
            # normalize reward by number of nodes
            # 然后通过奖励列表反向迭代，计算每个奖励的累计奖励，并将结果存储在sum_rewards中
            # 在迭代过程中，每个奖励都会除以环境中节点的数量，以进行归一化
            reward /= env.graph.num_nodes
            # 最后，将sum_rewards列表反转，以便按照时间顺序存储累计奖励，然后将其返还
            sum_rewards.append(reward + self.gamma * sum_rewards[-1])
        sum_rewards = sum_rewards[::-1]
        # 通过len获取环境状态的长度，然后遍历这个长度的范围
        for i in range(len(env.states)):
            # 遍历过程中，检查i+self.n_step是否小于len，即检查是否有足够的状态来构成一个n_step
            # 如果有，就将状态，行动，i+n_step步状态以及奖励添加到经验回放中
            if i + self.n_step < len(env.states):
                self.memory.push(
                    torch.tensor(env.states[i], dtype=torch.long), 
                    torch.tensor([env.actions[i]], dtype=torch.long), 
                    torch.tensor(env.states[i + self.n_step], dtype=torch.long),
                    torch.tensor([sum_rewards[i] - (self.gamma ** self.n_step) * sum_rewards[i + self.n_step]], dtype=torch.float),
                    env.graph)
            # 如果等于，则说明当前状态为最后一个状态
            # 此时只能使用当前状态，不能使用下一个状态
            elif i + self.n_step == len(env.states):
                self.memory.push(
                    torch.tensor(env.states[i], dtype=torch.long), 
                    torch.tensor([env.actions[i]], dtype=torch.long), 
                    None,
                    torch.tensor([sum_rewards[i]], dtype=torch.float),  
                    env.graph)


    def fit(self):
        '''fit on a batch sampled from replay memory'''
        # optimize model
        sample_size = self.batch_size if len(self.memory) >= self.batch_size else len(self.memory)
        # need to fix dimension and restrict action space
        # 从经验回放内存中抽样sample_size个transition，并将其转换为状态，动作，奖励和下一个状态
        transitions = self.memory.sample(sample_size)
        # 将transition变为批次
        batch = Transition(*zip(*transitions))
        # 创建掩码non_final_mask,如果下一个状态不是终止状态，则将其设置为True
        # non_final_mask 张量的每个元素对应于 batch.next_state 中的一个状态，如果该状态是非最终状态，则对应的元素值为 True，否则为 False。
        # 这样的布尔掩码可以在后续的计算中用于选择非最终状态的数据。
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)),
            dtype=torch.bool, device=self.device)
        #print('non_final_mask',non_final_mask.shape)
        # 它将非终止状态的下一个状态和对应的图存储在列表non...states和non...states_graphs中

        # non_final_next_states 列表中包含的是所有非最终状态的状态对象。
        non_final_next_states = [s for s in batch.next_state if s is not None]
        print('non_final_next_states:',non_final_next_states)
        print('batch.states:',batch.state)
        # non_final_next_states_graphs 列表中包含的是所有非最终状态的图对象。
        non_final_next_states_graphs = [batch.graph[i] for i, s in enumerate(batch.next_state) if s is not None]
        state_graphs = [batch.graph[i] for i, s in enumerate(batch.state)if s is not None]
        print('state_graphs:',state_graphs)
        print('non_final_next_states_graphs', non_final_next_states_graphs)
        # 它将状态，动作，奖励批次拼接在一起，并将图批次春促在列表graph_batch中
        state_batch = batch.state
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        print('state_batch:', state_batch)
        # graph batch for setting up training batch
        graph_batch = batch.graph
        # 使用setup_graph_input方法创建一个输入数据的批次，并将其传递给模型。
        # 然后它从模型输出中提取状态动作值，并将其存储在state_action_values中
        state_action_values = self.model(self.setup_graph_input(graph_batch, state_batch, action_batch)).squeeze(dim=1)
        print('state_action_values:',state_action_values)
        # 最后，将下一个状态的值初始化为零，并将非终止状态的下一个状态的值更新为模型输出中的最大值
        next_state_values = torch.zeros(sample_size, device=self.device)
        target_values = torch.zeros(sample_size, device=self.device)
        #print('next_state_values:',next_state_values.shape)
        Q_targets_next = torch.zeros(sample_size, device=self.device)
        # 计算损失并优化
        # 首先检查，是否有非终止状态的下一个状态，如果有，则分别使用目标网络和当前网络计算非终止状态下一个状态的状态动作值，并将其存储在next_state_values中
        if len(non_final_next_states) > 0:
            if self.double_dqn:
                batch_non_final = self.setup_graph_input(non_final_next_states_graphs, non_final_next_states)
                print('batch_non_final:',batch_non_final)
                #279
                print('batch_non_final.batch:',batch_non_final.batch.shape)
                # 接下来，它将非终止状态的下一个状态的状态动作值更新为最大值，并将其限制在0以上。
                # 这么做是为了保证状态动作值是正数，因为状态动作值是预期回报的估计值，应该是非负的

                next_state_values[non_final_mask] = scatter_max(
                    self.target(batch_non_final).squeeze(dim=1).add_(torch.cat(non_final_next_states).to(self.device) * (-1e5)),
                    batch_non_final.batch)[0].clamp_(min=0).detach()
                print('next_state_values:',next_state_values)

                """begin"""
                #Q_targets_next[non_final_mask] = self.target(batch_non_final).detach()
                #print('Q_targets_next:',Q_targets_next.shape)
                #print('Q_targets_next.max(1)[0]:',next_state_values.max(0)[0].unsqueeze(-1).shape)
                logsum = torch.logsumexp( \
                    (next_state_values - next_state_values.max(0)[0].unsqueeze(-1)) / entropy_tau, 0).unsqueeze(-1).to(self.device)
                print('logsum:',logsum.shape)
                print('next_state_values.max(0)[0]:',next_state_values.max(0)[0].unsqueeze(-1).shape)
                tau_log_pi_next = next_state_values - next_state_values.max(0)[0].unsqueeze(-1) - entropy_tau * logsum.to(self.device)
                print('tau_log_pi_next:',tau_log_pi_next.shape)
                pi_target = F.softmax(next_state_values / entropy_tau, dim=0).to(self.device)
                print('pi_target:',tau_log_pi_next.shape)
                Q_target = (self.gamma * (pi_target * (next_state_values - tau_log_pi_next))).to(self.device)
                """end"""

                #print('batch_non_final.batch',batch_non_final.batch.shape)
            else:
                batch_non_final = self.setup_graph_input(non_final_next_states_graphs, non_final_next_states)

                """begin"""
                Q_targets_next = self.target(batch_non_final).detach()
                logsum = torch.logsumexp( \
                    (Q_targets_next - Q_targets_next.max(1)[0].unsqueeze(-1)) / entropy_tau, 1).unsqueeze(-1)
                tau_log_pi_next = Q_targets_next - Q_targets_next.max(1)[0].unsqueeze(-1) - entropy_tau * logsum
                pi_target = F.softmax(Q_targets_next / entropy_tau, dim=1)
                Q_target = (self.gamma * (pi_target * (Q_targets_next - tau_log_pi_next)).sum(
                    1)).unsqueeze(-1)
                """end"""

                next_state_values[non_final_mask] = scatter_max(
                    self.model(batch_non_final).squeeze(dim=1).add_(torch.cat(non_final_next_states).to(self.device) * (-1e5)),
                    batch_non_final.batch)[0].clamp_(min=0).detach()
        # 计算预期状态动作值，即将下一个状态值乘以衰减因子的n_step次方，并加上奖励
        # y
        """begin"""
        batch_state = self.setup_graph_input(state_graphs, batch.state)
        non_state_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.state)),
            dtype=torch.bool, device=self.device)
        target_values[non_state_mask] = scatter_max(
            self.target(batch_state).squeeze(dim=1).add_(torch.cat(batch.state).to(self.device) * (-1e5)),
            batch_state.batch)[0].clamp_(min=0).detach()

        print('batch_state:',batch_state)
        logsum = torch.logsumexp((self.target(self.setup_graph_input(state_graphs, state_batch, action_batch)).squeeze(dim=1) - target_values.to(self.device)) / entropy_tau, 0).unsqueeze(-1)
        print('target_values',target_values.shape)
        print('self.setup_graph_input(graph_batch, state_batch, action_batch).shape',self.target(self.setup_graph_input(graph_batch, state_batch, action_batch)).shape)
        log_pi = (self.target(self.setup_graph_input(state_graphs, state_batch, action_batch)).squeeze(dim=1) - target_values.to(self.device) - entropy_tau * logsum.to(self.device))
        print('logsum:',logsum)
        print(self.target(self.setup_graph_input(state_graphs, state_batch, action_batch)).squeeze(dim=1))
        print(target_values)
        print('logsum.shape:',logsum.shape)
        print(log_pi.shape)
        print('log_pi:',log_pi)
        print('batch.action:',torch.cat(batch.action))

        #print(torch.cat(batch.action).shape)
        #munchausen_addon = log_pi.gather(0, torch.cat(batch.action).unsqueeze(-1).to(self.device))
        munchausen_addon = log_pi.unsqueeze(-1).to(self.device)
        print('Q_target:',Q_target.shape)
        #munchausen_reward = (torch.cat(batch.reward).to(self.device) + self.alpha * torch.clamp(munchausen_addon, min=-1, max=0).to(self.device)).to(self.device)
        m_reward =reward_batch.to(self.device)
        print('torch.cat(batch.reward):',m_reward)
        print('munchausen_addon:',munchausen_addon)
        munchausen_addon_new = self.alpha * torch.clamp(munchausen_addon, min=-1, max=0).squeeze(1)
        print('munchausen_addon_new.shape:',munchausen_addon_new.shape)
        print('munchausen_addon_new',munchausen_addon_new)
        print('reward_batch:', reward_batch)
        munchausen_reward = m_reward + munchausen_addon_new
        """end"""
        print('munchausen_reward.shape:',munchausen_reward.shape)
        print('munchausen_reward::',munchausen_reward)
        Q_targets = (munchausen_reward + Q_target)
        print('Q_targets:',Q_targets)
        #expected_state_action_values = next_state_values * self.gamma ** self.n_step + reward_batch.to(self.device)
        # 计算损失，使用损失函数计算状态动作值和预期状态动作值之间差异

        # state_action_values是Q
        # loss为(y-Q)**2
        loss = self.criterion(state_action_values, Q_targets)
        # 使用优化器对模型进行优化，根据损失函数梯度更新模型参数
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    def soft_update(self ):
        """Soft update model parameters.
        θ_target = τ*θ_local + (1 - τ)*θ_target
        Params
        ======
            local_model (PyTorch model): weights will be copied from
            target_model (PyTorch model): weights will be copied to
            tau (float): interpolation parameter
        """
        if self.double_dqn:
            for target_param, local_param in zip(self.target.parameters(), self.model.parameters()):
                target_param.data.copy_(self.TAU * local_param.data + (1.0 - self.TAU) * target_param.data)
            return True
        return False
    # 更新目标网络
    # def update_target_net(self):
    #     # if double dqn, update target network if needed
    #     # 检查是否为double dqn，如果是的话则将当前网络参数复制到目标网络上
    #     if self.double_dqn:
    #         self.target.load_state_dict(self.model.state_dict())
    #         return True
    #     return False
    # 模型保存
    def save_model(self, file_name):
        cwd = os.getcwd()
        torch.save(self.model.state_dict(), os.path.join(cwd, file_name))

# Transition内容
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward', 'graph'))

class ReplayMemory(object):
    '''random replay memory'''
    # 初始化函数，capacity制定了内存的最大容量
    def __init__(self, capacity):
        # temporily save 1-step snapshot
        self.buffer = deque([], maxlen=capacity)
    # 将一个状态转换添加到经验回放内存中，这个方法接受任意数量的参数，这些参数会被封装成一个Transition对象并添加到内存中
    def push(self, *args):
        '''Save a transition'''
        self.buffer.append(Transition(*args))
    # 经验回放中随机抽取batch_size个transition，并返回一个transition
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    # 返回经验回放内存中transition的数量
    def __len__(self):
        return len(self.buffer)


Agent = DQAgent
