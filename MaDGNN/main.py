import argparse
import sys
import os
import time
import datetime
import numpy as np
import torch
import utils.graph_utils as graph_utils
import rl_agents
import environment
import runner
import logging

torch.manual_seed(123)
np.random.seed(123)


# Set up logger
logging.basicConfig(
   format='%(asctime)s:%(levelname)s:%(message)s',
   level=logging.INFO
)
parser = argparse.ArgumentParser(description='INF-GNN-RL')
parser.add_argument('--budget', type=int, default=10, help='budget to select the source node set')
parser.add_argument('--graph', type=str, metavar='GRAPH_PATH', default='D:/ToupleGOD-MAIN/test_data/Wiki-2.txt', help='path to the graph file')
parser.add_argument('--agent', type=str, metavar='AGENT_CLASS', default='Agent', help='class to use for the agent. Must be in the \'agent\' module.')
parser.add_argument('--model', type=str, default='Tripling', help='model name')
parser.add_argument('--model_file', type=str, default='tripling-4.3-MDQNnew-20000（chosen）', help='model file name')
parser.add_argument('--epoch', type=int, metavar='nepoch', default=20001, help='number of epochs')
parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
parser.add_argument('--bs', type=int, default=16, help='mini batch size for training')
parser.add_argument('--n_step', type=int, default=1, help='n step transitions in RL')
parser.add_argument('--cpu', action='store_true', default=False, help='use CPU')
parser.add_argument('--test', action='store_true', default=True, help='test performance of model')
parser.add_argument('--environment_name', metavar='ENV_CLASS', type=str, default='IM', help='Class to use for the environment. Must be in the \'environment\' module')

def main():
    ##### Load Arguments #####
    ##### 加载参数 #####
    args = parser.parse_args()
    logging.info('Loading graph %s' % args.graph)

    ##### Set Device #####
    ##### 使用GPU #####
    device = torch.device('cuda' if not(args.cpu) and torch.cuda.is_available() else 'cpu')
    args.device = device

    ##### Load Graph #####
    # 如果指定的args.graph是一个目录，那么它会加载该目录下所有的非隐藏文件作3.为图形。
    # 如果args.graph是一个文件，那么它将只加载这个文件。所有加载的图形保存在graph_lst列表中。
    # read multiple graphs
    if os.path.isdir(args.graph):
        path_graphs = [os.path.join(args.graph, file_g) for file_g in os.listdir(args.graph) if not file_g.startswith('.')]
    else: # read one graph
        path_graphs = [args.graph]
    #graph_lst = [graph_utils.read_graph(path_g, ind=0, direct4ed=False) for path_g in path_graphs]
    graph_lst = [graph_utils.read_graph(path_g, ind=0, directed=True) for path_g in path_graphs]
    for i in range(len(path_graphs)):
        graph_lst[i].path_graph = path_graphs[i]
    #设置一些环境参数，如是否使用双DQN，模型文件路径等。
    args.graphs = graph_lst
    args.double_dqn = True
    #如果不在测试模式，那么它会创建一个以当前时间戳命名的文件夹，作为保存模型文件的目录。
    if not args.test: # for training of tripling
        time_stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H_%M_%S')
        if not os.path.exists(time_stamp):
            os.makedirs(time_stamp)

        args.model_file = os.path.join(time_stamp, args.model_file)
    #设置一些与模型相关的参数，如时间步长T，记忆库大小memory_size，隐藏层的维度reg_hidden，嵌入维度embed_dim等。
    args.T = 3
    args.memory_size = 50000
    args.reg_hidden = 32
    if args.model == 'Tripling':
        args.embed_dim = 50
    else:
        args.embed_dim = 64

    ##### Load Agent #####
    logging.info(f'Loading agent {args.model}')
    agent = rl_agents.Agent(args)
    
    ##### Load Environment #####
    # create environment
    # 创建两个环境对象，train_env 和 test_env。这两个对象由 environment.Environment 类创建，
    # 参数包括环境名称、图列表、预算（可能是指某种资源或时间的限制）以及用于创建环境的两种方法（'RR' 和 'MC'）
    logging.info('Loading environment %s' % args.environment_name)
    train_env = environment.Environment(args.environment_name, graph_lst, args.budget, method='RR', use_cache=True)
    test_env = environment.Environment(args.environment_name, graph_lst, args.budget, method='MC', use_cache=True)
    
    ##### Load Runner and Start Running #####
    # 创建一个 runner.Runner 对象 my_runner，该对象使用 train_env 和 test_env，以及一个代理（可能是一个机器学习模型）。
    # 如果不在测试模式下，则训练模型，否则进行测试。
    print("Running a single instance simulation")
    my_runner = runner.Runner(train_env, test_env, agent, not(args.test))
    if not(args.test):
        my_runner.train(args.epoch, args.model_file, 'list_cumul_reward.txt')##不用**********
    else:
        my_runner.test(num_trials=10)

if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    print(f'Total time usage: {end_time - start_time:.2f} seconds')
