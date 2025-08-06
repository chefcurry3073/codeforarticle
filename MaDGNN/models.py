import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_scatter import scatter_mean, scatter_add, scatter_softmax, scatter_max
from torch.nn import Embedding
from torch.utils.data import DataLoader
from torch_geometric.utils.num_nodes import maybe_num_nodes
import utils.graph_utils as graph_utils
from collections import deque
from tqdm import tqdm
from torch_geometric.nn import SAGEConv

# 接下来是一系列用于设置随机数种子的操作，以确保代码的可复现性。
# 最后，定义了一个小常量EPS，其值为1e-15。
random.seed(123)
torch.manual_seed(123)
np.random.seed(123)

EPS = 1e-15

# 用于实现论文中描述的结构到向量（Structure2Vector）的深度学习模型，
# 特别是设计用于强化学习的深度Q网络
class S2V_DQN(nn.Module):
    ''' to check and verify with the design in the paper '''
    def __init__(self, reg_hidden, embed_dim, node_dim, edge_dim, T, w_scale, avg=False):
        '''w_scale=0.01, node_dim=2, edge_dim=4'''
        # reg_hidden: 结构到向量模型中隐藏层的维度。
        # embed_dim: 图结构嵌入的维度，即向量的长度。
        # node_dim: 节点的维度。
        # edge_dim: 边的维度。
        # T: 结构到向量模型的迭代次数，即图嵌入的迭代次数。
        # w_scale: 一个缩放参数，用于初始化模型权重。
        # avg=False: 一个布尔参数，用于指定在结构到向量模型的迭代过程中是否采用平均值。如果为True，则使用平均值。
        super(S2V_DQN, self).__init__()
        # depth of structure2vector
        self.T = T # number of graph embedding iterations
        self.embed_dim = embed_dim # p
        self.reg_hidden = reg_hidden
        self.avg = avg

        # input node to latent
        self.w_n2l = torch.nn.Parameter(torch.Tensor(node_dim, embed_dim))
        torch.nn.init.normal_(self.w_n2l, mean=0, std=w_scale)

        # input edge to latent
        self.w_e2l = torch.nn.Parameter(torch.Tensor(edge_dim, embed_dim))
        torch.nn.init.normal_(self.w_e2l, mean=0, std=w_scale)

        # linear node conv
        self.p_node_conv = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.p_node_conv, mean=0, std=w_scale)

        # trans node 1
        self.trans_node_1 = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.trans_node_1, mean=0, std=w_scale)

        # trans node 2
        self.trans_node_2 = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.trans_node_2, mean=0, std=w_scale)

        if self.reg_hidden > 0:
            # self.h1_weight: 表示第一个隐藏层的权重矩阵，形状为(2 * embed_dim, reg_hidden)。
            # 这个权重矩阵用于将图嵌入的表示映射到正则化隐藏层。初始化方式是随机正态分布。
            self.h1_weight = torch.nn.Parameter(torch.Tensor(2 * embed_dim, reg_hidden))
            torch.nn.init.normal_(self.h1_weight, mean=0, std=w_scale)
            # self.h2_weight: 表示第二个隐藏层的权重矩阵，形状为(reg_hidden, 1)。
            # 这个权重矩阵用于将正则化隐藏层的表示映射到一个单一的值。初始化方式同样是随机正态分布。
            self.h2_weight = torch.nn.Parameter(torch.Tensor(reg_hidden, 1))
            torch.nn.init.normal_(self.h2_weight, mean=0, std=w_scale)
            # self.last_w: 保存了最后一个权重矩阵，即self.h2_weight。
            self.last_w = self.h2_weight
        else:
            self.h1_weight = torch.nn.Parameter(torch.Tensor(2 * embed_dim, 1))
            torch.nn.init.normal_(self.h1_weight, mean=0, std=w_scale)
            self.last_w = self.h1_weight

        # S2V scatter message passing
        # 根据前面设置的avg参数，选择使用scatter_mean（求平均）还是scatter_add（求和）的函数。
        # 这些函数通常用于图神经网络中的消息传递过程，将节点的邻居信息进行聚合。
        self.scatter_aggr = (scatter_mean if self.avg else scatter_add)


    def forward(self, data):
        '''
           xv: observation, nodes selected are 1, not selected yet are 0
           adj: adjacency matrix of the whole graph

           node_feat, edge_feat, adj in pytorch_geometric batch for varying
           graph size

           node_input/node_feat: (batch_size x num_node) x node_feat
           edge_input/edge_feat: (batch_size x num_edge) x edge_feat
           adj: (batch_size x num_node) x num_node, sparse might be better
           action_select: batch_size x 1
           data.y: action_select, processed so that it can be directly used
                   in a batch
           rep_global: in a batch, graph embedding for each node

        '''
        # (batch_size x num_node) x embed_size
        # num_node can vary for different graphs
        data.x = torch.matmul(data.x, self.w_n2l)
        data.x = F.relu(data.x)
        # (batch_size x num_edge) x embed_size
        # num_edge can vary for different graphs
        data.edge_attr = torch.matmul(data.edge_attr, self.w_e2l)

        for _ in range(self.T):
            # (batch_size x num_node) x embed_size
            # p_node_conv是线性节点卷积，在上文有初始化
            # 将节点特征转换为边特征
            msg_linear = torch.matmul(data.x, self.p_node_conv)

            # n2esum_param sparse matrix to aggregate node embed to edge embed
            # (batch_size x num_edge) x embed_size
            # 利用边特征和便属性，将边特征聚合到节点特征中
            # 这个聚合过程是通过一个稀疏矩阵‘n2esum_param’来完成的
            n2e_linear = msg_linear[data.edge_index[0]]
            # (batch_size x num_edge) x embed_size
            edge_rep = torch.add(n2e_linear, data.edge_attr)
            edge_rep = F.relu(edge_rep)

            # e2nsum_param sparse matrix to aggregate edge embed to node embed
            # (batch_size x num_node) x embed_size
            # 将边特征聚合到节点特征中
            e2n = self.scatter_aggr(edge_rep, data.edge_index[1], dim=0, dim_size=data.x.size(0))
            # 通过两个线性变换，将节点特征进行线性变换
            # (batch_size x num_node) x embed_size
            data.x = torch.add(torch.matmul(e2n, self.trans_node_1),
                               torch.matmul(data.x, self.trans_node_2))
            # 并通过Relu函数激活
            data.x = F.relu(data.x)

        # subgsum_param sparse matrix to aggregate node embed to graph embed
        # batch_size x embed_size
        # torch_scatter can do broadcasting

        # 将节点嵌入data.x按照batch进行聚合，得到图嵌入y_potential
        y_potential = self.scatter_aggr(data.x, data.batch, dim=0)
        # can concatenate budget to global representation
        # 如果有action选择的数据(data.y)，则从节点嵌入中提取出action选择的节点嵌入
        if data.y is not None: # Q func given a
            # batch_size x embed_size
            action_embed = data.x[data.y]
            # batch_size x (2 x embed_size)
            # 将action选择的节点嵌入和图嵌入拼接在一起，得到一个新的节点嵌入矩阵（‘embed_s_a’）
            embed_s_a = torch.cat((action_embed, y_potential), dim=-1) # ConcatCols
            # 如果reg_hidden>0,表示需要正则化，通过一个线性变换和Relu激活函数处理新的节点嵌入矩阵
            last_output = embed_s_a
            if self.reg_hidden > 0:
                # batch_size x reg_hidden
                # 得到最终节点嵌入last_output
                hidden = torch.matmul(embed_s_a, self.h1_weight)
                last_output = F.relu(hidden)
            # batch_size x 1
            # 通过一个线性变换，得到最终的预测值**********
            q_pred = torch.matmul(last_output, self.last_w)

            # 返回最终预测值
            return q_pred

        # 如果没有action选择的数据
        # 则将所有的节点嵌入和图嵌入拼接在一起，得到一个新的节点嵌入矩阵

        else: # Q func on all a
            rep_y = y_potential[data.batch]
            embed_s_a_all = torch.cat((data.x, rep_y), dim=-1) # ConcatCols

            last_output = embed_s_a_all

            # 如果reg_hidden>0,表示需要正则化
            if self.reg_hidden > 0:
                # 通过一个线性变换和relu函数处理新的节点嵌入矩阵
                hidden = torch.matmul(embed_s_a_all, self.h1_weight)
                last_output = torch.relu(hidden)
            # 通过线性变换，得到最终预测值
            q_on_all = torch.matmul(last_output, self.last_w)

            return q_on_all


class NoisyLinear(nn.Module):
    def __init__(self, input_dim, output_dim, std_init=0.4):
        super(NoisyLinear, self).__init__()

        # 输入维度
        self.input_dim = input_dim
        # 输出维度
        self.output_dim = output_dim
        # 初始的标准差
        self.std_init = std_init

        # nn.Parameter()：向模型中注册一个参与梯度计算、参与更新的变量
        self.weight_mu = nn.Parameter(torch.FloatTensor(output_dim, input_dim))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(output_dim, input_dim))
        self.bias_mu = nn.Parameter(torch.FloatTensor(output_dim))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(output_dim))

        # register_buffer()：向模型中注册一个不参与梯度计算、不参与更新的变量
        self.register_buffer('weight_epsilon', torch.FloatTensor(output_dim, input_dim))
        self.register_buffer('bias_epsilon', torch.FloatTensor(output_dim))

        self.training = True
        self.reset_parameters()
        self.reset_noise()

    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma.mul(self.weight_epsilon.clone().detach())
            bias = self.bias_mu + self.bias_sigma.mul(self.bias_epsilon.clone().detach())
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.weight_mu.size(1))
        # uniform_()：从均匀分布中抽样数值进行填充
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        # fill_()：用某个数值进行填充
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.weight_sigma.size(1)))

        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.bias_sigma.size(0)))

    def reset_noise(self):
        epsilon_in = self.scale_noise(self.input_dim)
        epsilon_out = self.scale_noise(self.output_dim)
        # copy_()：将传入tensor对象的参数复制给调用的tensor对象
        # A.ger(B)：将A的元素依次乘以B的元素，进行扩维
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(self.scale_noise(self.output_dim))

    def scale_noise(self, size):
        # randn()：产生指定大小的，正态分布的采样点
        x = torch.randn(size)
        # sign()：一个符号函数，>0返回1，=0返回0，<0返回-1
        # mul()：两个同等大小的矩阵进行点乘
        x = x.sign().mul(x.abs().sqrt())
        return x


class Tripling(nn.Module):
    ''' the tripling GNN RL model '''
    def __init__(self, embed_dim, sgate_l1_dim, tgate_l1_dim, T, hidden_dims, w_scale):
        '''
        embed_dim=50 -> 2*50+1
        T: number of layers of tripling
        '''
        super(Tripling, self).__init__()
        self.embed_dim = embed_dim
        # 表示门控单元的第一层维度
        self.sgate_l1_dim = sgate_l1_dim
        self.tgate_l1_dim = tgate_l1_dim
        # 表示GNN中的层数
        self.T = T
        # 复制一份
        self.hidden_dims = hidden_dims.copy()
        # also include initial embed dim
        # 确保初始节点嵌入的维度作为第一层的输入维度。
        # 在hidden_dims列表开头插入embed_dim，表示初始的嵌入维度。
        self.hidden_dims.insert(0, embed_dim)


        # 初始化一个ParameterList用于存储 tripling GNN 中的转换权重。
        self.trans_weights = nn.ParameterList()
        # 这些也都是参数列表，可能用于图神经网络中的不同部分，例如自注意力、邻居注意力、边注意力等。
        # state GNN
        # 存储输入门的权重函数
        self.influgate_etas = nn.ParameterList()
        # 存储状态的权重函数
        self.state_weights_self = nn.ParameterList()
        # 存储邻居的权重参数
        self.state_weights_neibor = nn.ParameterList()
        # weights for edge attention and edge weight
        # 存储状态的注意力权重参数
        self.state_weights_attention = nn.ParameterList()
        # 存储边权重参数
        self.state_weights_edge = nn.ParameterList()

        # source GNN
        # 存储源节点的beta参数。Beta参数可能用于控制信息传递的强度。
        self.source_betas = nn.ParameterList()
        # 用于存储源节点的一级门控（sourcegate_layer1）和二级门控（sourcegate_layer2）层。
        # 门控层可能用于控制信息的流动。
        self.sourcegate_layer1s = nn.ModuleList()
        self.sourcegate_layer2s = nn.ModuleList()
        # 分别用于存储源节点自连接、邻居连接和状态转移的权重。
        self.conv1 = nn.ModuleList()
        self.conv2 = nn.ModuleList()

        self.source_weights_self = nn.ParameterList()
        self.source_weights_neibor = nn.ParameterList()
        # 用于存储源节点与状态之间的权重参数
        self.source_weights_state = nn.ParameterList()
        # weights for edge attention and edge weight
        # 用于存储源节点边缘注意力（edge attention）和边缘权重（edge weight）的权重
        self.source_weights_attention = nn.ParameterList()
        self.source_weights_edge = nn.ParameterList()

        # target GNN
        # 用于存储目标节点的tau参数。Tau参数可能用于控制信息传递的强度。
        self.target_taus = nn.ParameterList()
        # 用于存储目标节点的一级门控（sourcegate_layer1）和二级门控（sourcegate_layer2）层。
        # 门控层可能用于控制信息的流动。
        self.targetgate_layer1s = nn.ModuleList()
        self.targetgate_layer2s = nn.ModuleList()
        # 分别用于存储目标节点自连接、邻居连接和状态转移的权重。
        self.target_weights_self = nn.ParameterList()
        self.target_weights_neibor = nn.ParameterList()
        self.target_weights_state = nn.ParameterList()
        # weights for edge attention and edge weight
        # 用于存储目标节点边缘注意力（edge attention）和边缘权重（edge weight）的权重。
        self.target_weights_attention = nn.ParameterList()
        self.target_weights_edge = nn.ParameterList()
        #self.noisyLinear1 = nn.ModuleList()
        #self.noisyLinear2 = nn.ModuleList()

        self.conv1 = SAGEConv(self.hidden_dims[0]*2+2, self.hidden_dims[0]*2+2, aggr='mean')
        #self.conv2 = SAGEConv(self.hidden_dims[0], self.hidden_dims[0], aggr='mean')

        for i in range(1, T+1):
            # 这些参数是不同层的权重矩阵，用于转换节点的隐藏状态。
            # 这些权重被添加到self.trans_weights列表中，并使用正态分布初始化，平均值为0，标准差为w_scale。
            self.trans_weights.append(torch.nn.Parameter(torch.Tensor(self.hidden_dims[i-1], self.hidden_dims[i])))
            torch.nn.init.normal_(self.trans_weights[-1], mean=0, std=w_scale)
            ######## state GNN ########
            # 这些参数都是用正态分布初始化的，平均值为0，标准差为w_scale。
            '''influgate_etas 维度：2*hidden_dims'''
            self.influgate_etas.append(torch.nn.Parameter(torch.Tensor(2*self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.influgate_etas[-1], mean=0, std=w_scale)
            self.state_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_self[-1], mean=0, std=w_scale)
            self.state_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_neibor[-1], mean=0, std=w_scale)
            self.state_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_attention[-1], mean=0, std=w_scale)
            self.state_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_edge[-1], mean=0, std=w_scale)

            ######## source GNN ########
            # 与上述的state GNN定义类似
            '''source_betas 维度：2*hidden_dims'''
            self.source_betas.append(torch.nn.Parameter(torch.Tensor(2*self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.source_betas[-1], mean=0, std=w_scale)
            self.sourcegate_layer1s.append(torch.nn.Linear(self.hidden_dims[i-1], sgate_l1_dim, True))
            self.sourcegate_layer2s.append(torch.nn.Linear(sgate_l1_dim, self.hidden_dims[i], True))



            # 改
            #self.sourcegate_layer1s.append(torch.nn.Linear(self.hidden_dims[i-1], self.hidden_dims[i], True))

            #self.noisyLinear1.append(NoisyLinear(self.hidden_dims[i], self.hidden_dims[i], std_init=0.1))

            self.source_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_self[-1], mean=0, std=w_scale)
            self.source_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_neibor[-1], mean=0, std=w_scale)
            self.source_weights_state.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_state[-1], mean=0, std=w_scale)
            self.source_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_attention[-1], mean=0, std=w_scale)
            self.source_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_edge[-1], mean=0, std=w_scale)

            ######## target GNN ########
            self.target_taus.append(torch.nn.Parameter(torch.Tensor(2*self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.target_taus[-1], mean=0, std=w_scale)
            self.targetgate_layer1s.append(torch.nn.Linear(self.hidden_dims[i-1], tgate_l1_dim, True))
            self.targetgate_layer2s.append(torch.nn.Linear(tgate_l1_dim, self.hidden_dims[i], True))

            # 改
            #self.targetgate_layer1s.append(torch.nn.Linear(self.hidden_dims[i - 1], self.hidden_dims[i], True))
            #self.noisyLinear2.append(NoisyLinear(self.hidden_dims[i], self.hidden_dims[i], std_init=0.1))

            self.target_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_self[-1], mean=0, std=w_scale)
            self.target_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_neibor[-1], mean=0, std=w_scale)
            self.target_weights_state.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_state[-1], mean=0, std=w_scale)
            self.target_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_attention[-1], mean=0, std=w_scale)
            self.target_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_edge[-1], mean=0, std=w_scale)

        #self.noisyLinear1 = NoisyLinear(self.hidden_dims[2],self.hidden_dims[2],std_init=0.1)
        #self.noisyLinear2 = NoisyLinear(self.hidden_dims[2],self.hidden_dims[2],std_init=0.1)
        #noisy

        #self.noisyLinear1 = NoisyLinear(1,1,std_init=0.1)
        #self.noisyLinear2 = NoisyLinear(1,1,std_init=0.1)
        # dqn

        # self.theta1 = torch.nn.Parameter(torch.Tensor(3*self.hidden_dims[-1], 1))：
        # 创建了四个参数矩阵theta1，theta2,theta3,theta4，theta1 大小为3*self.hidden_dims[-1] x 1。
        # 根据论文，这个参数应该是把三种GNN输出融合在一起得到的最终的Q函数
        self.noisyLinear = NoisyLinear(3*self.hidden_dims[-1],3*self.hidden_dims[-1],std_init=0.1)
        self.theta1 = torch.nn.Parameter(torch.Tensor(3*self.hidden_dims[-1], 1))
        torch.nn.init.normal_(self.theta1, mean=0, std=w_scale)
        self.theta2 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta2, mean=0, std=w_scale)
        self.theta3 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta3, mean=0, std=w_scale)
        self.theta4 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta4, mean=0, std=w_scale)

    # 实现了一个基于消息传递的图神经网络模型
    def forward(self, data):
        ''' take initial node embedding as input,
            do tripling message propogation
        '''
        # 分别表示源节点和目标节点的嵌入向量，它们被用来计算节点之间的转移。
        #print(data.x.shape)
        middle = self.conv1(data.x,data.edge_index)
        source_influ =middle[:, :self.hidden_dims[0]]
        #[:, :self.hidden_dims[0]]
        #source_influ = self.conv1(source_influ,data.edge_index[:, :self.hidden_dims[0]])
        #print('source_influ:',source_influ.shape)
        #middle_target = self.conv2(data.x[:, self.hidden_dims[0]:2*self.hidden_dims[0]],data.edge_index)
        target_influ = middle[:, self.hidden_dims[0]:2*self.hidden_dims[0]]
        #[:, self.hidden_dims[0]:2*self.hidden_dims[0]]
        #target_influ = self.conv2(target_influ,data.edge_index[:, self.hidden_dims[0]:2*self.hidden_dims[0]])
        #print('target_influ:',target_influ.shape)
        state = data.x[:, -1]
        for i in range(0, self.T):
            # 计算源节点和目标节点的转移，然后将它们连接起来。
            # 分别表示经过转移矩阵self.trans_weights[i]变换后的源节点和目标节点的嵌入向量。
            # 应该各自代表wk*S,wk*T
            trans_source_influ = torch.matmul(source_influ, self.trans_weights[i])
            trans_target_influ = torch.matmul(target_influ, self.trans_weights[i])
            #print('trans_source_influ:',trans_source_influ.shape)
            #print('trans_weights:',self.trans_weights[i].shape)
            #print('trans_target_influ:',trans_target_influ.shape)
            # 将[wk*S,wk*T]进行拼接
            # trans_influ将源节点和目标节点的转移连接起来，形成新的节点嵌入。
            trans_influ = torch.cat((trans_source_influ[data.edge_index[0]], trans_target_influ[data.edge_index[1]]), dim=-1)
            #print('data.ege_index[0]:',data.edge_index[0].shape)
            #print('data.ege_index[1]:',data.edge_index[1].shape)
            #print('trans_influ:',trans_influ.shape)
            ######## state GNN ########
            # 所以e_uv就是ηk*[wk*S,wk*T],再经过LeakyRelu
            # 此公式完全按照文章*********************************
            # e_uv是经过Leaky ReLU激活函数处理后的节点嵌入，用于计算边的权重。
            e_uv = torch.matmul(trans_influ, self.influgate_etas[i]).squeeze(dim=1)
            #print('influgate_etas', self.influgate_etas[i].shape)
            #print('e_uv:',e_uv.shape)

            #e_uv = F.leaky_relu(e_uv, 0.2)
            #PReLU= torch.nn.PReLU(num_parameters=1,init=0.25).to(device=0)
            #e_uv = PReLU(e_uv)
            elu = torch.nn.ELU()
            e_uv = elu(e_uv)

            # influgate是边的权重，通过softmax函数归一化处理。
            # 文章中公式(7)
            influgate = scatter_softmax(e_uv, data.edge_index[1])
            #print('influgate_1:',influgate.shape)
            # weighted sum of attention and edge weight
            # influgate和data.edge_weight（边的权重）经过加权求和后，更新边的权重。
            # 文中公式8

            influgate = influgate * self.state_weights_attention[i] + data.edge_weight * self.state_weights_edge[i]
            #print('influgate_2:',influgate.shape)
            #print('state_weights_attention:',self.state_weights_attention[i].shape)
            #print('state_weights_edge:',self.state_weights_edge[i].shape)
            # 文中公式8
            # a_v表示更新的状态，通过sigmoid函数进行归一化处理。
            a_v = scatter_add(influgate * state[data.edge_index[0]], data.edge_index[1], dim_size=data.x.size(0))
            #print('a_v:',a_v.shape)
            # 更新的状态乘以(1 - data.x[:, -1])是为了保留旧的状态的一部分，然后加上新的状态的一部分。
            # 文章中公式9，得到新的XV（k+1）
            new_state = torch.sigmoid(state * self.state_weights_self[i] + a_v * self.state_weights_neibor[i])
            new_state = new_state * (1 - data.x[:, -1]) + data.x[:, -1]
            #print('new_state:',new_state.shape)
            ######## source GNN ########

            # 在源节点子网络中，首先通过torch.matmul(trans_influ, self.source_betas[i])计算源节点和其邻居节点的权重，
            # 然后经过Leaky ReLU激活函数处理后，通过scatter_softmax函数对源节点进行softmax归一化处理，
            # 得到源节点与其邻居节点的注意力权重alpha_vw。
            f_vw = torch.matmul(trans_influ, self.source_betas[i]).squeeze(dim=1)
            #print('f_vw:',f_vw.shape)



            #f_vw = F.leaky_relu(f_vw, 0.2)

            f_vw = elu(f_vw)
            #PReLU2  = torch.nn.PReLU(num_parameters=1,init=0.25).to(device=0)
            #f_vw = PReLU2(f_vw)


            alpha_vw = scatter_softmax(f_vw, data.edge_index[0])
            #print('alpha_vw1:',alpha_vw.shape)
            # weighted sum of attention and edge weight
            # 更新公式11中前半部分
            alpha_vw = alpha_vw * self.source_weights_attention[i] + data.edge_weight * self.source_weights_edge[i]
            #print('alpha_vw2:',alpha_vw.shape)
            # 更新公式11中的sourcegate 3层MLP
            # 注意力权重alpha_vw与边的权重相乘，得到源节点与其邻居节点的加权和，这个加权和被用来更新源节点的状态。
            # 原始：sourcegate = F.leaky_relu(self.sourcegate_layer2s[i](F.leaky_relu(self.sourcegate_layer1s[i](target_influ[data.edge_index[1]]), 0.2)), 0.2)

            #sourcegate = F.leaky_relu(self.sourcegate_layer2s[i](F.leaky_relu(self.sourcegate_layer1s[i](target_influ[data.edge_index[1]]), 0.2)), 0.2)
            sourcegate = elu(self.sourcegate_layer2s[i](F.leaky_relu(self.sourcegate_layer1s[i](target_influ[data.edge_index[1]]))))

            #print('sourcegate1:',sourcegate.shape)
            #if i == 2:
            #sourcegate = F.leaky_relu(self.sourcegate_layer1s[i](target_influ[data.edge_index[1]]), 0.2)
            #sourcegate = self.noisyLinear1[i](sourcegate)


            # 最终公式11得到的bvk
            b_v = scatter_add(alpha_vw.unsqueeze(dim=1) * sourcegate, data.edge_index[0], dim=0, dim_size=data.x.size(0))
            #print('b_v:',b_v.shape)

            # 有了bvk，求解公式12
            #new_source_influ = F.leaky_relu(trans_source_influ * self.source_weights_self[i] + b_v * self.source_weights_neibor[i] + (state * self.source_weights_state[i]).unsqueeze(dim=1))
            new_source_influ = elu(trans_source_influ * self.source_weights_self[i] + b_v * self.source_weights_neibor[i] + (state * self.source_weights_state[i]).unsqueeze(dim=1))


            #print('new_source_influ:',new_source_influ.shape)

            ######## target GNN ########

            # 目标节点子网络与源节点子网络的计算过程类似，但是计算的是目标节点与其邻居节点的权重。
            d_uv = torch.matmul(trans_influ, self.target_taus[i]).squeeze(dim=1)
            #print('d_uv:',d_uv.shape)



            #d_uv = F.leaky_relu(d_uv, 0.2)

            d_uv = elu(d_uv)
            #PReLU3 = torch.nn.PReLU(num_parameters=1,init=0.25).to(device=0)
            #d_uv = PReLU3(d_uv)


            phi_uv = scatter_softmax(d_uv, data.edge_index[1])
            #print('phi_uv1:',phi_uv.shape)
            # weighted sum of attention and edge weight
            phi_uv = phi_uv * self.target_weights_attention[i] + data.edge_weight * self.target_weights_edge[i]
            #print('phi_uv2:',phi_uv.shape)
            #targetgate = PReLU3(self.targetgate_layer2s[i](PReLU3(self.targetgate_layer1s[i](source_influ[data.edge_index[0]]))))
            targetgate = elu(self.targetgate_layer2s[i](F.leaky_relu(self.targetgate_layer1s[i](source_influ[data.edge_index[0]]))))
            #if i == 2:
            #print('targetgate1:',targetgate.shape)
            # 尝试双层
            #targetgate = F.leaky_relu(self.targetgate_layer1s[i](source_influ[data.edge_index[0]]), 0.2)
            #targetgate = self.noisyLinear2[i](targetgate)

            #print('targetgate2:',targetgate.shape)
            c_v = scatter_add(phi_uv.unsqueeze(dim=1) * targetgate, data.edge_index[1], dim=0, dim_size=data.x.size(0))
            #print('c_v:',c_v.shape)
            new_target_influ = elu(trans_target_influ * self.target_weights_self[i] + c_v * self.target_weights_neibor[i] + (state * self.target_weights_state[i]).unsqueeze(dim=1))
            #print('new_target_influ:',new_target_influ.shape)
            #print('**************finish********************')
            # 最后，将更新后的源节点和目标节点的状态赋值给state变量，
            # 更新后的源节点嵌入向量赋值给source_influ变量，更新后的目标节点嵌入向量赋值给target_influ变量
            state = new_state
            source_influ = new_source_influ
            target_influ = new_target_influ
            #print('state:',state.shape)
        # 预测一个给定状态下采取某个动作的价值函数（Q function）
        # RL (threshold or minus X; r-hop out-neibors or all nodes)
        # minus X, all nodes
        elu1 = torch.nn.ELU()
        if data.y is not None: # Q func given a
            # 首先，通过source_influ[data.y]获取源节点（source node）的影响力，其中data.y表示当前动作节点（action node）的标签。

            # calculate the S_a to all T not activated
            S_v = source_influ[data.y] # only action nodes
            X_v = state[data.y].unsqueeze(-1)
            # 通过布尔索引not_y和not_selected筛选出非动作节点（non-action node）和非激活节点（non-active node）。
            # not the action node

            # 通过布尔索引not_y和not_selected筛选出非动作节点
            # 其中not_y的维度与目标节点的数量一样，选出未被选择的节点
            not_y = torch.ones(target_influ.size(0), dtype=torch.bool, device=data.y.device)
            not_y[data.y] = False
            # not active nodes
            # 从data.x的最后一列中选择元素值为0的部分
            # 如果节点状态未激活（为0），则对应的not_selected相应位置为True
            not_selected = data.x[:, -1] == 0

            # 使用逻辑与操作符将not_y和not_selected两个布尔张量进行逻辑操作
            # 得到一个新的bool张量not_idx,表示未被激活且未被选择
            not_idx = torch.logical_and(not_y, not_selected)
            # 根据not_idx，从data.batch中选取相应的批次索引
            batch_idx = data.batch[not_idx]
            # 从target_influ中选择相应的未被选择且未被激活节点的目标节点影响值。
            T_u = target_influ[not_idx]

            # get seed nodes
            # 这段代码中的is_idx通过比较data.x[:, -1]最后一列的值是否等于1来筛选出满足条件的节点。
            # 表示已经被激活的节点
            # 然后，batch_is_idx从data.batch中提取对应索引的批次信息。
            # 最后，S_w从source_influ中提取对应索引的源节点影响力。
            is_idx = data.x[:, -1] == 1
            batch_is_idx = data.batch[is_idx]
            S_w = source_influ[is_idx]
            # 接下来，通过scatter_add函数将种子节点（seed node）的影响力S_w和目标节点（target node）的影响力T_u分别与对应的批次索引（batch index）进行scatter加法操作，得到新的影响力。
            # 最后，通过多层感知机（Multilayer Perceptron，MLP）模型self.theta1将上述计算结果进行线性变换，得到最终的Q预测值q_pred。
            # 即公式16***********
            q_pred = elu1(torch.cat([torch.matmul(S_v, self.theta2), torch.matmul(scatter_add(S_w, batch_is_idx, dim=0, dim_size=data.batch[-1].item()+1), self.theta4), torch.matmul(scatter_add(T_u, batch_idx, dim=0, dim_size=data.batch[-1].item()+1), self.theta3)], dim=-1))
            mid_q_pred = self.noisyLinear(q_pred)
            q_pred = torch.matmul(mid_q_pred,self.theta1)
            #print('q_pred:',q_pred.shape)
            return q_pred
        # 对所有动作（all actions）进行Q函数计算的逻辑
        else: # Q func on all a
            # 对于已经激活的节点（即data.x[:, -1] == 1），将目标节点的影响力设置为0，意味着在计算Q函数时不考虑已经激活的节点。
            target_influ[data.x[:, -1] == 1] = 0.0 # not count the activation to already active nodes
            # state[data.x[:, -1] == 1] = 1.0：将已经激活的节点的状态设置为1.0。
            state[data.x[:, -1] == 1] = 1.0 # set activate node state to 1.0
            state1 = state.unsqueeze(-1)
            # 复制源节点的影响力，以便后续计算。
            source_influ_copy = source_influ.clone()
            # sum up only seed nodes for each mini-graph

            # 对于未激活的节点（即data.x[:, -1] == 0），将源节点的影响力设置为0。
            # 通过scatter_add操作计算每个mini-graph中种子节点的和，并将结果进行复制和平铺。
            source_influ[data.x[:, -1] == 0] = 0.0
            source_influ_w = scatter_add(source_influ, data.batch, dim=0).repeat_interleave(scatter_add(torch.ones(data.batch.size(0), dtype=torch.long, device=data.batch.device), data.batch), dim=0)
            # no need to calculate Q value for a seed as action
            # 将已经激活的节点的源节点影响力设置为0，表示在计算Q函数时不考虑已经激活的节点。
            source_influ_w[data.x[:, -1] == 1] = 0.0
            source_influ_copy[data.x[:, -1] == 1] = 0.0
            # 过多层感知机（MLP）模型计算Q函数值。具体来说，先将源节点影响力、种子节点影响力和目标节点影响力进行线性变换，
            # 然后将它们拼接在一起，并通过Leaky ReLU激活函数进行非线性变换，最后再进行一次线性变换得到Q函数值。
            #print("theta1:",self.theta1.shape)
            #print('source_influ_copy:',source_influ_copy.shape)
            #print("theta2:",self.theta2.shape)
            #print("theta3:",self.theta3.shape)
            #print('source_influ_w:',source_influ_w.shape)
            #print("theta4:",self.theta4.shape)
            q_on_all = elu1(torch.cat([torch.matmul(source_influ_copy, self.theta2), torch.matmul(source_influ_w, self.theta4), torch.matmul(scatter_add(target_influ, data.batch, dim=0).repeat_interleave(scatter_add(torch.ones(data.batch.size(0), dtype=torch.long, device=data.batch.device), data.batch), dim=0) - target_influ, self.theta3)], dim=-1))
            mid_q_on_all = self.noisyLinear(q_on_all)
            q_on_all = torch.matmul(mid_q_on_all,self.theta1)
            #print('q_on_all:',q_on_all.shape)
            return q_on_all

#  DeepWalk 算法为图（graph）中的节点生成初始的嵌入（embedding）。
# def get_init_node_embed(graph, num_epochs, device):
#     ''' use deep walk to generate initial node embedding
#         according to the graph structure (node connection and edge weight)
#     '''
#     # 这行代码初始化了一个名为 DeepWalkNeg 的模型，并设置了一系列的参数，例如嵌入维度、随机游走的长度等。
#     # 最后，使用 .to(device) 将模型移动到指定的计算设备上。
#     model = DeepWalkNeg(graph, embedding_dim=50, walk_length=3, r_hop=5, r_hop_size=5,
#         walks_per_node=50, num_negative_samples=5, restart=0.15, sparse=True).to(device)
#     # 使用模型的 loader 方法初始化了一个数据加载器，用于在训练过程中批量加载数据
#     loader = model.loader(batch_size=32, shuffle=True, num_workers=0)
#     # 初始化了一个 SparseAdam 优化器
#     optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
#     # 这个函数中，首先将模型设置为训练模式，然后使用一个循环遍历数据加载器中的所有批次，计算损失函数并进行反向传播和参数更新。最后，返回平均损失。
#     def train():
#         model.train()
#         total_loss = 0
#         for pos_rw, neg_rw in loader:
#             optimizer.zero_grad()
#             loss = model.loss(pos_rw.to(device), neg_rw.to(device))
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item()
#         return total_loss / len(loader)
#     # 执行了指定数量的训练周期。在每个周期中，调用 train 函数进行训练，并保存返回的损失值。
#     for epoch in range(num_epochs):
#         loss = train()
#     # 在训练完成后，这行代码调用模型生成节点嵌入，并使用 detach() 方法断开计算图，将嵌入移动到 CPU 上，并创建一个克隆。
#     # 最终，这个函数返回这些节点嵌入。
#     return model().detach().cpu().clone()
#
#
# class DeepWalkNeg(nn.Module):
#
#     def __init__(self, graph, embedding_dim, walk_length, r_hop, r_hop_size,
#                  walks_per_node=1, num_negative_samples=1, restart=0.5, sparse=False):
#         super().__init__()
#
#         self.graph = graph
#         self.embedding_dim = embedding_dim # dimension of S / T, dim(X)=1
#         # 随机游走的长度减1，因为在随机游走过程中，每个节点都会被访问一次，所以长度应该是 walk_length - 1。
#         self.walk_length = walk_length - 1 # number of steps of walking
#         # 每个节点被访问的次数。
#         self.walks_per_node = walks_per_node
#         # 跳转半径及其半径内节点的数量
#         self.r_hop = r_hop
#         self.r_hop_size = r_hop_size
#         # 定义了随机游走过程中的重启概率。
#         self.restart = restart
#         # 定义了生成负样本的数量
#         self.num_negative_samples = num_negative_samples
#         # 定义了一个嵌入层，它接受图中的节点数量、嵌入维度和稀疏性作为输入。
#
#
#         # 相当于每一行代表每一个点，且每一行为输入向量
#         self.embedding = Embedding(graph.num_nodes, embedding_dim*2+1, sparse=sparse)
#
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         self.embedding.reset_parameters()
#     # 返回图中节点的嵌入表示。
#     # 如果batch是None，它将返回所有节点的嵌入。否则，它将根据batch中的节点索引选择相应的嵌入。
#     def forward(self, batch=None):
#         ''' return the embeddings for the nodes in :obj:`batch`. '''
#         emb = self.embedding.weight
#         return emb if batch is None else emb.index_select(0, batch)
#     # 返回一个DataLoader对象，该对象将节点范围（即图中的所有节点）作为输入，
#     # 并使用sample方法（未在代码中定义）作为collate_fn。**kwargs参数将用于初始化DataLoader。
#     def loader(self, **kwargs):
#         return DataLoader(range(self.graph.num_nodes),
#                           collate_fn=self.sample, **kwargs)
#     # 生成一个路径，该路径从给定的起始节点开始，并在每个步骤有restart的概率回到起始节点。
#     # 在其余情况下，它将向当前节点的子节点中随机选择一个节点作为下一步。路径的长度由walk_len指定。
#     def random_walk(self, start, walk_len, restart=0.5, rand=random.Random()):
#         ''' generate random walks following deep walk
#         Args:
#             start: start node
#             walk_length: the length of one walk
#             restart: restart probability
#             rand: used to randomly select the next node in a walk
#         '''
#         path = [start]
#         for _ in range(walk_len):
#             cur = path[-1]
#             if len(self.graph.get_children(cur)) > 0 and rand.random() >= restart:
#                 path.append(rand.choice(self.graph.get_children(cur)))
#             else: # also restart if can't walk forward
#                 path.append(path[0])
#         return path
#
#     def r_hop_neibors(self, start, r_hop):
#         # 通过广度优先搜索（breadth-first search）找到起始节点start的r_hop跳转邻居节点。
#         ''' return r hop neibors by breadth-first search '''
#         nodes_set = {start}
#         queue = deque(nodes_set)
#         for _ in range(r_hop):
#             curr_nodes = set()
#             while len(queue) != 0:
#                 curr_node = queue.popleft()
#                 curr_nodes.update(child for child in self.graph.get_children(curr_node) if not(child in nodes_set))
#             if len(curr_nodes) == 0:
#                 break
#             queue.extend(curr_nodes)
#             nodes_set |= curr_nodes
#         #包含了从起始节点 start 出发，经过 r_hop 步跳转可以到达的所有邻居节点。
#         return list(nodes_set)
#
#     def pos_sample(self, batch):
#         # 这是一个方法，用于为正样本进行采样。
#         ''' can rewrite to parallelism '''
#         batch = batch.repeat(self.walks_per_node)
#         r_hop_n = {}
#         walks = []
#         for b in batch:
#             s = b.item()
#             rw = self.random_walk(s, self.walk_length, restart=self.restart)
#             # sampling from r-hop context
#             if s not in r_hop_n:
#                 r_hop_n[s] = self.r_hop_neibors(s, self.r_hop)
#             rw.extend(random.choices(r_hop_n[s], k=self.r_hop_size))
#
#             walks.append(rw)
#         return torch.tensor(walks, dtype=torch.long)
#
#     def neg_sample(self, batch):
#         # 这是一个方法，用于为负样本进行采样。
#         batch = batch.repeat(self.walks_per_node * self.num_negative_samples)
#
#         rw = torch.randint(self.graph.num_nodes,
#                            (batch.size(0), self.walk_length+self.r_hop_size))
#         rw = torch.cat([batch.view(-1, 1), rw], dim=-1)
#
#         return rw
#
#     def sample(self, batch):
#         # 这是一个方法，用于同时为正样本和负样本进行采样。
#         if not isinstance(batch, torch.Tensor):
#             batch = torch.tensor(batch)
#         return self.pos_sample(batch), self.neg_sample(batch)
#
#     # 这段代码实现了一个损失函数，它使用正随机游走和负随机游走来计算图的嵌入表示的损失。
#     # 正随机游走试图最大化相似节点之间的相似性得分，而负随机游走试图最小化不相似节点之间的相似性得分。
#     # 这种损失函数通常用于学习节点嵌入的方法中，例如LINE（Large-scale Information Network Embedding）等。
#     def loss(self, pos_rw, neg_rw):
#         ''' computes the loss given positive and negative random walks. '''
#
#         # Positive loss
#         # 从pos_rw中提取起始节点和剩余节点（即游走路径的其余部分）
#         start, rest = pos_rw[:, 0], pos_rw[:, 1:].contiguous()
#         # 计算正随机游走的输出表示
#         # 使用节点嵌入方法（self.embedding）将起始节点和剩余节点的索引转换为嵌入表示。
#         h_start = self.embedding(start).view(pos_rw.size(0), 1, self.embedding_dim*2+1)
#         h_rest = self.embedding(rest.view(-1)).view(pos_rw.size(0), -1, self.embedding_dim*2+1)
#
#         # 这行代码是计算输出的公式，其中u代表起始节点，v代表上下文节点。
#         # 公式表示的是起始节点的嵌入与上下文节点的嵌入之间的点积，然后加上上下文节点的嵌入。
#         # start: u, context: v
#         # Xu * Su * Tv + Xv
#         # 这行代码执行上述公式，其中h_start和h_rest是嵌入表示，它们通过逐元素乘法和加法操作组合在一起。
#         # 最后，使用.view(-1)将输出重新调整为正确的形状。
#         out = (h_start[:, :, -1] * (h_start[:, :, :self.embedding_dim] * h_rest[:, :, self.embedding_dim:self.embedding_dim*2]).sum(dim=-1) + h_rest[:, :, -1]).view(-1)
#         # 计算正随机游走的损失。使用sigmoid函数将输出转换为概率，然后计算负对数似然（即分类错误率）。最后，使用.mean()计算平均损失。
#         pos_loss = -torch.log(torch.sigmoid(out) + EPS).mean()
#         # 开始计算负随机游走的损失。负随机游走的目标是生成一个不可能出现在真实随机游走中的节点序列，从而为模型引入对抗性学习。
#         # Negative loss
#         start, rest = neg_rw[:, 0], neg_rw[:, 1:].contiguous()
#
#         h_start = self.embedding(start).view(neg_rw.size(0), 1, self.embedding_dim*2+1)
#         h_rest = self.embedding(rest.view(-1)).view(neg_rw.size(0), -1, self.embedding_dim*2+1)
#
#         # start: u, context: v
#         # Xu * Su * Tv + Xv
#         out = (h_start[:, :, -1] * (h_start[:, :, :self.embedding_dim] * h_rest[:, :, self.embedding_dim:self.embedding_dim*2]).sum(dim=-1) + h_rest[:, :, -1]).view(-1)
#         # 计算负随机游走的损失。这次使用了1减去sigmoid函数的结果，然后计算对数的负平均值来得到损失。
#         neg_loss = -torch.log(1 - torch.sigmoid(out) + EPS).mean()
#
#         return pos_loss + neg_loss
#
#     def __repr__(self) -> str:
#         return (f'{self.__class__.__name__}({self.embedding.weight.size(0)}, '
#                 f'{self.embedding.weight.size(1)})')
def get_init_node_embed(graph, num_epochs, device):
    ''' use deep walk to generate initial node embedding
        according to the graph structure (node connection and edge weight)
    '''
    model = GraphSAGE1(graph, in_channels=257, hidden_channels=128,out_channels=101,walk_length=3, r_hop=5, r_hop_size=5,
        walks_per_node=50, num_negative_samples=5, restart=0.15, sparse=True).to(device)

    loader = model.loader(batch_size=32, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

    def train():
        model.train()
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    for epoch in range(num_epochs):
        loss = train()

    return model().detach().cpu().clone()

class GraphSAGE1(torch.nn.Module):
    def __init__(self, graph,in_channels,hidden_channels, out_channels,walk_length, r_hop, r_hop_size,
                 walks_per_node=1, num_negative_samples=1, restart=0.5, sparse=False):
        super(GraphSAGE1, self).__init__()
        self.hidden_channels = hidden_channels
        self.conv1 = SAGEConv(in_channels, self.hidden_channels, aggr='max')  # 第一层GraphSAGE卷积层
        self.conv2 = SAGEConv(self.hidden_channels, out_channels, aggr='mean')  # 第二层GraphSAGE卷积层
        self.graph = graph
        #self.embedding_dim = embedding_dim # dimension of S / T, dim(X)=1
        self.walk_length = walk_length - 1 # number of steps of walking
        self.walks_per_node = walks_per_node
        self.r_hop = r_hop
        self.r_hop_size = r_hop_size
        self.restart = restart
        self.num_negative_samples = num_negative_samples
        self.embedding = Embedding(graph.num_nodes, 257, sparse=sparse)
        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()


        #print(self.embedding.weight.shape)
    def forward(self,batch = None):
        #print(self.embedding.embedding_dim)
        x = self.embedding.weight
        x = x.to(device = 0)
        #print('初始x：',x.shape)
        #edge_index = data.edge_index
        edge_index =torch.tensor(self.graph.from_to_edges(), dtype=torch.long).t().contiguous().to(device = 0)
        #print('edge_index:',edge_index)
        # 第一层卷积后应用ReLU激活函数
        x = self.conv1(x, edge_index).to(device = 0)
        #print('x通过第一层：',x.shape)
        x = F.relu(x).to(device = 0)
        # 第二层卷积
        x = self.conv2(x, edge_index).to(device = 0)
        #print('x通过第二层：',x.shape)
        embeddings = x  # 保存第二层的输出作为节点嵌入

        return embeddings if batch is None else embeddings.index_select(0,batch)
    # def forward(self, batch=None):
    #     ''' return the embeddings for the nodes in :obj:`batch`. '''
    #     emb = self.embedding.weight
    #     return emb if batch is None else emb.index_select(0, batch)
    def loader(self, **kwargs):
        return DataLoader(range(self.graph.num_nodes),
                          collate_fn=self.sample, **kwargs)
    def random_walk(self, start, walk_len, restart=0.5, rand=random.Random()):
        ''' generate random walks following deep walk
        Args:
            start: start node
            walk_length: the length of one walk
            restart: restart probability
            rand: used to randomly select the next node in a walk
        '''
        path = [start]
        for _ in range(walk_len):
            cur = path[-1]
            if len(self.graph.get_children(cur)) > 0 and rand.random() >= restart:
                path.append(rand.choice(self.graph.get_children(cur)))
            else: # also restart if can't walk forward
                path.append(path[0])
        return path

    def r_hop_neibors(self, start, r_hop):
        ''' return r hop neibors by breadth-first search '''
        nodes_set = {start}
        queue = deque(nodes_set)
        for _ in range(r_hop):
            curr_nodes = set()
            while len(queue) != 0:
                curr_node = queue.popleft()
                curr_nodes.update(child for child in self.graph.get_children(curr_node) if not(child in nodes_set))
            if len(curr_nodes) == 0:
                break
            queue.extend(curr_nodes)
            nodes_set |= curr_nodes
        return list(nodes_set)

    def pos_sample(self, batch):
        ''' can rewrite to parallelism '''
        batch = batch.repeat(self.walks_per_node)
        r_hop_n = {}
        walks = []
        for b in batch:
            s = b.item()
            rw = self.random_walk(s, self.walk_length, restart=self.restart)
            # sampling from r-hop context
            if s not in r_hop_n:
                r_hop_n[s] = self.r_hop_neibors(s, self.r_hop)
            rw.extend(random.choices(r_hop_n[s], k=self.r_hop_size))

            walks.append(rw)
        return torch.tensor(walks, dtype=torch.long)

    def neg_sample(self, batch):
        batch = batch.repeat(self.walks_per_node * self.num_negative_samples)

        rw = torch.randint(self.graph.num_nodes,
                           (batch.size(0), self.walk_length+self.r_hop_size))
        rw = torch.cat([batch.view(-1, 1), rw], dim=-1)

        return rw

    def sample(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.tensor(batch)
        return self.pos_sample(batch), self.neg_sample(batch)

    def loss(self, pos_rw, neg_rw):
        ''' computes the loss given positive and negative random walks. '''

        # Positive loss
        start, rest = pos_rw[:, 0], pos_rw[:, 1:].contiguous()

        h_start = self.embedding(start).view(pos_rw.size(0), 1, 257)
        h_rest = self.embedding(rest.view(-1)).view(pos_rw.size(0), -1, 257)
        #print("h_start:",h_start.shape)
        #print("h_rest:",h_rest.shape)

        # start: u, context: v
        # Xu * Su * Tv + Xv
        out = (h_start[:, :, -1] * (h_start[:, :, :128] * h_rest[:, :, 128:256]).sum(dim=-1) + h_rest[:, :, -1]).view(-1)

        pos_loss = -torch.log(torch.sigmoid(out) + EPS).mean()

        # Negative loss
        start, rest = neg_rw[:, 0], neg_rw[:, 1:].contiguous()

        h_start = self.embedding(start).view(neg_rw.size(0), 1, 257)
        h_rest = self.embedding(rest.view(-1)).view(neg_rw.size(0), -1, 257)
        #print("h_start:",h_start.shape)
        #print("h_rest:",h_rest.shape)

        # start: u, context: v
        # Xu * Su * Tv + Xv
        out = (h_start[:, :, -1] * (h_start[:, :, :128] * h_rest[:, :, 128:256]).sum(dim=-1) + h_rest[:, :, -1]).view(-1)

        neg_loss = -torch.log(1 - torch.sigmoid(out) + EPS).mean()

        return pos_loss + neg_loss
    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.embedding.weight.size(0)}, '
                f'{self.embedding.weight.size(1)})')
class S2V_DUEL(nn.Module):
    ''' structure2vector + dueling deep Q network '''
    def __init__(self, reg_hidden, embed_dim, len_pre_pooling, len_post_pooling, T):
        super(S2V_DUEL, self).__init__()
        # depth of structure2vector
        self.T = T
        self.embed_dim = embed_dim
        self.reg_hidden = reg_hidden
        self.len_pre_pooling = len_pre_pooling
        self.len_post_pooling = len_post_pooling
        self.mu_1 = torch.nn.Parameter(torch.Tensor(1, embed_dim))
        torch.nn.init.normal_(self.mu_1, mean=0, std=0.01)
        self.mu_2 = torch.nn.Linear(embed_dim, embed_dim, True)
        torch.nn.init.normal_(self.mu_2.weight, mean=0, std=0.01)

        self.list_pre_pooling = []
        for i in range(self.len_pre_pooling):
            pre_lin = torch.nn.Linear(embed_dim, embed_dim, bias=True)
            torch.nn.init.normal_(pre_lin.weight, mean=0, std=0.01)
            self.list_pre_pooling.append(pre_lin)

        self.list_post_pooling = []
        for i in range(self.len_post_pooling):
            post_lin =torch.nn.Linear(embed_dim, embed_dim, bias=True)
            torch.nn.init.normal_(post_lin.weight, mean=0, std=0.01)
            self.list_post_pooling.append(post_lin)
        self.q_1 = torch.nn.Linear(embed_dim, embed_dim, bias=True)
        torch.nn.init.normal_(self.q_1.weight, mean=0, std=0.01)
        self.q_2 = torch.nn.Linear(embed_dim, embed_dim, bias=True)
        torch.nn.init.normal_(self.q_2.weight, mean=0, std=0.01)

        if self.reg_hidden > 0:
            self.q_reg = torch.nn.Linear(2 * embed_dim, self.reg_hidden)
            torch.nn.init.normal_(self.q_reg.weight, mean=0, std=0.01)
            # define dueling
            self.fc_value = torch.nn.Linear(self.reg_hidden, 4 * self.reg_hidden)
            self.fc_adv = torch.nn.Linear(self.reg_hidden, 4 * self.reg_hidden)
            self.value = torch.nn.Linear(4 * self.reg_hidden, 1)
            self.adv = torch.nn.Linear(4 * self.reg_hidden, 1)
        else:
            # define dueling
            self.fc_value = torch.nn.Linear(2 * embed_dim, 8 * embed_dim)
            self.fc_adv = torch.nn.Linear(2 * embed_dim, 8 * embed_dim)
            self.value = torch.nn.Linear(8 * embed_dim, 1)
            self.adv = torch.nn.Linear(8 * embed_dim, 1)

        torch.nn.init.normal_(self.fc_value.weight, mean=0, std=0.01)
        torch.nn.init.normal_(self.fc_adv.weight, mean=0, std=0.01)
        torch.nn.init.normal_(self.value.weight, mean=0, std=0.01)
        torch.nn.init.normal_(self.adv.weight, mean=0, std=0.01)

    def forward(self, xv, adj):
        # structure2vector
        minibatch_size = xv.shape[0]
        num_node = xv.shape[1]
        for t in range(self.T):
            if t == 0:
                mu = torch.matmul(xv, self.mu_1).clamp(0) # used as ReLU
            else:
                mu_1 = torch.matmul(xv, self.mu_1).clamp(0)
                # before pooling:
                for i in range(self.len_pre_pooling):
                    mu = self.list_pre_pooling[i](mu).clamp(0)
                mu_pool = torch.matmul(adj, mu)
                # after pooling
                for i in range(self.len_post_pooling):
                    mu_pool = self.list_post_pooling[i](mu_pool).clamp(0)
                mu_2 = self.mu_2(mu_pool)
                mu = torch.add(mu_1, mu_2).clamp(0)
        # Q network
        q_1 = self.q_1(torch.matmul(xv.transpose(1,2), mu)).expand(minibatch_size, num_node, self.embed_dim)
        q_2 = self.q_2(mu)
        q_ = torch.cat((q_1, q_2), dim=-1)
        if self.reg_hidden > 0:
            q_reg = self.q_reg(q_).clamp(0)
            # insert dueling
            value = self.fc_value(torch.mean(q_reg, dim=1, keepdim=True)).clamp(0) # aggregate over all nodes embeddings
            adv = self.fc_adv(q_reg).clamp(0)

            value = self.value(value)
            adv = self.adv(adv)

            advAverage = torch.mean(adv, dim=1, keepdim=True) # aggregate advantage over all nodes
            q = value + adv - advAverage
        else:
            q_= q_.clamp(0)
            # insert dueling
            value = self.fc_value(torch.mean(q_, dim=1, keepdim=True)).clamp(0)
            adv = self.fc_adv(q_).clamp(0)

            value = self.value(value)
            adv = self.adv(adv)

            advAverage = torch.mean(adv, dim=1, keepdim=True)
            q = value + adv - advAverage
        return q


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GraphSAGE, self).__init__()
        self.hidden_channels = cfg.hidden_features
        self.conv1 = SAGEConv(in_channels, self.hidden_channels, aggr='mean')  # 第一层GraphSAGE卷积层
        self.conv2 = SAGEConv(self.hidden_channels, out_channels, aggr='mean')  # 第二层GraphSAGE卷积层

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        # 第一层卷积后应用ReLU激活函数
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        # 第二层卷积
        x = self.conv2(x, edge_index)
        embeddings = x  # 保存第二层的输出作为节点嵌入

        return x, embeddings


class myGraphSAGE_run():
    def train(self):
        t = time.time()
        dataset = load_cora_data()
        model = GraphSAGE(dataset.num_features, cfg.output_features).to(cfg.device)
        data = dataset
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=5e-4)

        model.train()
        for epoch in range(cfg.epoch):
            optimizer.zero_grad()
            output, _ = model(data)
            preds = output.max(dim=1)[1]
            loss_train = F.cross_entropy(output[data.train_mask], data.y[data.train_mask].long())
            correct = preds[data.train_mask].eq(data.y[data.train_mask]).sum().item()
            acc_train = correct / int(data.train_mask.sum())
            loss_train.backward()
            optimizer.step()
            loss_val = F.cross_entropy(output[data.val_mask], data.y[data.val_mask].long())
            correct = preds[data.val_mask].eq(data.y[data.val_mask]).sum().item()
            acc_val = correct / int(data.val_mask.sum())
            print('Epoch: {:04d}'.format(epoch + 1),
                  'loss_train: {:.4f}'.format(loss_train.item()),
                  'acc_train: {:.4f}'.format(acc_train),
                  'loss_val: {:.4f}'.format(loss_val.item()),
                  'acc_val: {:.4f}'.format(acc_val),
                  'time: {:.4f}s'.format(time.time() - t))
        torch.save(model, os.path.join(cfg.save_model_dir, 'latest.pth'))  # 模型保存

    def infer(self):
        # Create Test Processing
        dataset = load_cora_data()
        data = dataset
        model_path = os.path.join(cfg.save_model_dir, 'latest.pth')
        model = torch.load(model_path, map_location=torch.device(cfg.device))
        model.eval()
        output, _ = model(data)
        params = sum(p.numel() for p in model.parameters())
        preds = output.max(dim=1)[1]
        loss_test = F.cross_entropy(output[data.test_mask], data.y[data.test_mask].long())
        correct = preds[data.test_mask].eq(data.y[data.test_mask]).sum().item()
        acc_test = correct / int(data.test_mask.sum())
        print("Test set results:",
              "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test),
              'params={:.4f}k'.format(params / 1024))

    def get_embedding(self):
        # Create Test Processing
        dataset = load_cora_data()
        data = dataset
        model_path = os.path.join(cfg.save_model_dir, 'latest.pth')
        model = torch.load(model_path, map_location=torch.device(cfg.device))
        model.eval()
        with torch.no_grad():  # 关闭梯度计算
            _, GraphSAGE_embeddings = model(data)
        print("GraphSAGE_embeddings :",
              np.array(GraphSAGE_embeddings).shape)  # print : "node2vec_embeddings : (2708, 64)"

