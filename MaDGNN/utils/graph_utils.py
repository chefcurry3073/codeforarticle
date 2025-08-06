import copy
import time
import random
import math
import statistics
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix
from multiprocessing import Pool

#设置随机种子。这可以保证在后续的代码中，随机数生成器每次产生的随机数序列都是相同的，从而可以复现实验结果。
random.seed(123)
np.random.seed(123)


class Graph:
    ''' graph class '''
    def __init__(self, nodes, edges, children, parents): 
        self.nodes = nodes # set()
        # 这行代码将传入的边字典赋值给类的 edges 属性，该属性是一个字典（dict）类型的数据结构，用于存储图中的所有边。
        # 字典的键是边的起点和终点（src 和 dst），值是边的权重（weight）。
        self.edges = edges # dict{(src,dst): weight, }
        self.children = children # dict{node: set(), }
        self.parents = parents # dict{node: set(), }
        # transfer children and parents to dict{node: list, }
        # 这两段循环代码用于将 children 和 parents 字典中的集合排序，并将它们转换为列表类型。
        for node in self.children:
            self.children[node] = sorted(self.children[node])
        for node in self.parents:
            self.parents[node] = sorted(self.parents[node])

        self.num_nodes = len(nodes)
        self.num_edges = len(edges)
        # 这些是类的私有属性，用于存储图的邻接矩阵、从起点到终点的边以及从起点到终点的边的权重。
        self._adj = None
        self._from_to_edges = None
        self._from_to_edges_weight = None

    def get_children(self, node):
        ''' outgoing nodes '''
        return self.children.get(node, [])

    def get_parents(self, node):
        ''' incoming nodes '''
        return self.parents.get(node, [])
    # 概率P
    def get_prob(self, edge):
        return self.edges[edge]

    def get_adj(self):
        ''' return scipy sparse matrix '''
        if self._adj is None:
            self._adj = np.zeros((self.num_nodes, self.num_nodes))
            for edge in self.edges:
                # 对于每条边，将对应的邻接矩阵的值设置为边的权重。这里的边的权重可能是边的连接强度或者连接可能性等。
                self._adj[edge[0], edge[1]] = self.edges[edge] # may contain weight
            # 使用scipy的 csr_matrix 函数将普通矩阵转换为压缩稀疏行（CSR）格式的矩阵，这样可以节省存储空间并加速某些计算。
            self._adj = csr_matrix(self._adj)
        return self._adj
    #获取边的起点节点
    def from_to_edges(self):
        ''' return a list of edge of (src,dst) '''
        # 通过 list(self.edges.items()) 将 edges 字典转换为列表，其中每个元素是一个包含键值对的元组。
        # 这个步骤将返回一个列表，其中每个元素都是一个包含两个节点（边的起点和终点）的元组。
        if self._from_to_edges is None:
            self._from_to_edges_weight = list(self.edges.items())
            # 使用列表解析，将这个包含元组的列表转换为一个只包含起点节点的列表。
            self._from_to_edges = [p[0] for p in self._from_to_edges_weight]
        return self._from_to_edges
    #获取边的起点节点和权重。
    def from_to_edges_weight(self):
        ''' return a list of edge of (src, dst) with edge weight '''
        if self._from_to_edges_weight is None:
            self.from_to_edges()
        return self._from_to_edges_weight


def read_graph(path, ind=0, directed=False):
    ''' method to load edge as node pair graph '''
    parents = {}
    children = {}
    edges = {}
    nodes = set()

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not len(line) or line.startswith('#') or line.startswith('%'):
                continue
            # 使用row.split()将剩余的非空行拆分为两个元素（节点编号），分别赋值给src和dst。
            row = line.split()
            src = int(row[0]) - ind
            dst = int(row[1]) - ind
            nodes.add(src)
            nodes.add(dst)
            # 使用setdefault()方法，在children[src]中添加dst，同时在parents[dst]中添加src。
            # 这意味着如果src是dst的父节点，那么dst就是src的子节点。
            children.setdefault(src, set()).add(dst)
            parents.setdefault(dst, set()).add(src)
            edges[(src, dst)] = 0.0
            # 如果图是无向的（即directed=False），则还需要在children[dst]中添加src，同时在parents[src]中添加dst。
            # 这意味着在这时，src和dst之间存在双向的边。
            if not(directed):
                # regard as undirectional
                children.setdefault(dst, set()).add(src)
                parents.setdefault(src, set()).add(dst)
                edges[(dst, src)] = 0.0

    # change the probability to 1/indegree
    for src, dst in edges:
        edges[(src, dst)] = 1.0 / len(parents[dst])
        #edges[(src, dst)] = 0.5

    return Graph(nodes, edges, children, parents)

# def read_graph(path, ind=0, directed=False):
#     """
#     Load a graph from an edge list file, remap arbitrary node IDs to 0…N-1,
#     and return a Graph object with continuous indices.
#
#     Args:
#         path (str): Path to the edge list file.
#         ind (int): Offset to subtract from raw node IDs (default 0).
#         directed (bool): Whether to treat the graph as directed.
#
#     Returns:
#         Graph: A graph with nodes indexed 0…N-1.
#     """
#     parents = {}
#     children = {}
#     edges = {}
#     nodes = set()
#
#     with open(path, 'r') as f:
#         for line in f:
#             line = line.strip()
#             if not line or line.startswith('#') or line.startswith('%'):
#                 continue
#             row = line.split()
#             src = int(row[0]) - ind
#             dst = int(row[1]) - ind
#             nodes.add(src)
#             nodes.add(dst)
#
#             children.setdefault(src, set()).add(dst)
#             parents.setdefault(dst, set()).add(src)
#             edges[(src, dst)] = 0.0
#
#             if not directed:
#                 children.setdefault(dst, set()).add(src)
#                 parents.setdefault(src, set()).add(dst)
#                 edges[(dst, src)] = 0.0
#
#     # Assign each edge a default probability (e.g., 0.5)
#     for u, v in list(edges.keys()):
#         edges[(u, v)] = 0.5
#
#     # Remap node IDs to continuous range 0…N-1
#     old_ids = sorted(nodes)
#     id_map = {old_id: new_id for new_id, old_id in enumerate(old_ids)}
#     N = len(old_ids)
#
#     # Rebuild edges, children, parents with new IDs
#     new_edges = {
#         (id_map[u], id_map[v]): w
#         for (u, v), w in edges.items()
#     }
#     new_children = {
#         id_map[u]: [id_map[v] for v in nbrs]
#         for u, nbrs in children.items()
#     }
#     new_parents = {
#         id_map[u]: [id_map[v] for v in nbrs]
#         for u, nbrs in parents.items()
#     }
#
#     # Return a Graph with nodes 0…N-1
#     return Graph(
#         nodes=set(range(N)),
#         edges=new_edges,
#         children=new_children,
#         parents=new_parents
#     )
# computeMC 是使用马尔科夫链方法模拟影响力传播过程。
# 在每次试验中，从初始源节点开始，按照节点的邻居节点选择传播，并根据边的权重决定是否继续传播。
# 通过多次试验，计算期望影响力，即最终被影响的节点数量与试验次数的比值。这种计算方法常用于评估信息或行为在社交网络中的传播效果。

# graph: 表示一个图数据结构，其中包含了节点之间的关系和边的权重。
# S: 是一个节点集合，表示影响力传播的初始源节点集合。
# R: 表示进行影响力传播试验的次数。

# 评估给定的源节点集合在独立级联模型下的预期影响力
def computeMC(graph, S, R):
    ''' compute expected influence using MC under IC
        R: number of trials
    '''
    sources = set(S)
    inf = 0
    for _ in range(R):
        source_set = sources.copy()
        queue = deque(source_set)
        # 使用一个无限循环来模拟影响力传播过程：
        # curr_source_set = set(): 创建一个新的集合，用于存储当前层的节点。
        # 从队列中取出第一个节点，并遍历它的所有子节点（即邻居节点），如果该子节点不在源节点集合中且随机选择传播的概率大于等于当前边的权重，则将该子节点添加到curr_source_set中。
        # 如果队列不为空，继续从队列中取出下一个节点，并重复上述过程。当队列为空时，说明已经遍历了所有的源节点。
        # 将curr_source_set中的所有节点添加到source_set中，并更新影响力（inf += len(source_set)）。
        while True:
            curr_source_set = set()
            while len(queue) != 0:
                curr_node = queue.popleft()
                curr_source_set.update(child for child in graph.get_children(curr_node) \
                    if not(child in source_set) and random.random() <= graph.edges[(curr_node, child)])
            if len(curr_source_set) == 0:
                break
            queue.extend(curr_source_set)
            source_set |= curr_source_set
        inf += len(source_set)

    return inf / R
# 并行处理
def workerMC(x):
    ''' for multiprocessing '''
    return computeMC(x[0], x[1], x[2])

def computeRR(graph, S, R, cache=None):
    ''' compute expected influence using RR under IC
        R: number of trials
        The generated RR sets are not saved;
        We can save those RR sets, then we can use those RR sets
            for any seed set
        cache: maybe already generated list of RR sets for the graph
        l_c: a list of RR set covered, to compute the incremental score
            for environment step
    '''
    covered = 0
    generate_RR = False
    if cache is not None:
        if len(cache) > 0:
            return sum(any(s in RR for s in S) for RR in cache) * 1.0 / R * graph.num_nodes
        else:
            generate_RR = True
    for i in range(R):
        # generate one set
        source_set = {random.randint(0, graph.num_nodes - 1)}
        queue = deque(source_set)
        while True:
            curr_source_set = set()
            while len(queue) != 0:
                curr_node = queue.popleft()
                curr_source_set.update(parent for parent in graph.get_parents(curr_node) \
                    if not(parent in source_set) and random.random() <= graph.edges[(parent, curr_node)])
            if len(curr_source_set) == 0:
                break

            queue.extend(curr_source_set)
            source_set |= curr_source_set
        for s in S:
            if s in source_set:
                covered += 1
                break
        if generate_RR:
            cache.append(source_set)
    return covered * 1.0 / R * graph.num_nodes


def workerRR(x):
    ''' for multiprocessing '''
    return computeRR(x[0], x[1], x[2])

# 计算在独立级联（Independent Cascade, IC）模型下，给定种子集合 S 在图 graph 上的预期影响力。
# 该计算是通过模拟反向可达（Reverse Reachable, RR）集合来实现的。
def computeRR_inc(graph, S, R, cache=None, l_c=None):
    ''' compute expected influence using RR under IC
        R: number of trials
        The generated RR sets are not saved; 
        We can save those RR sets, then we can use those RR sets
            for any seed set
        cache: maybe already generated list of RR sets for the graph
        l_c: a list of RR set covered, to compute the incremental score
            for environment step
    '''
    # generate RR set
    covered = 0
    generate_RR = False
    if cache is not None:
        if len(cache) > 0:
            # might use break for efficiency for large seed set size or number of RR sets
            # 被覆盖的RR集合的比例乘以图的节点数，得到预期的影响力分数。
            return sum(any(s in RR for s in S) for RR in cache) * 1.0 / R * graph.num_nodes
        else:
            generate_RR = True

    for i in range(R):
        # generate one set
        source_set = {random.randint(0, graph.num_nodes - 1)}
        queue = deque(source_set)
        while True:
            curr_source_set = set()
            while len(queue) != 0:
                curr_node = queue.popleft()
                curr_source_set.update(parent for parent in graph.get_parents(curr_node) \
                    if not(parent in source_set) and random.random() <= graph.edges[(parent, curr_node)])
            if len(curr_source_set) == 0:
                break
            queue.extend(curr_source_set)
            source_set |= curr_source_set
        # compute covered(RR) / number(RR)
        for s in S:
            if s in source_set:
                covered += 1
                break
        if generate_RR:
            cache.append(source_set)
    return covered * 1.0 / R * graph.num_nodes

# 主要是生成一组随机种子节点的集合，并将它们打印出来，以供后续的随即传播模拟使用
if __name__ == '__main__':
    # path of the graph file
    path = "../soc-dolphins.txt"
    # number of parallel processes
    num_process = 5
    # number of trials
    num_trial = 10000
    # load the graph
    graph = read_graph(path, ind=1, directed=False)
    print('Generating seed sets:')
    list_S = []
    for _ in range(10):
      # 打印刚刚生成的种子节点集合
      list_S.append(random.sample(range(graph.num_nodes), k=random.randint(3, 10)))
      print(f'({str(list_S[-1])[1:-1]})')

    # 计算和打印基于随即传播模型的预期影响
    # cached single-process RR
    print('Cached single-process RR:')
    es_infs = []
    times = []
    time_1 = time.time()
    RR_cache = []
    for S in list_S:
      time_start = time.time()
      es_infs.append(computeRR(graph, S, num_trial, cache=RR_cache))
      times.append(time.time() - time_start)
    time_2 = time.time()

    for i in range(10):
      print(f'({len(list_S[i])}): {list_S[i]}; {times[i]:.2f} seconds; Score {es_infs[i]}')
    print(f'Total gross time: {time_2 - time_1:.2f} seconds')
    print(f'Total time: {sum(times):.2f} seconds')

    # 不使用缓存的单进程随机传播模拟
    # no-cache single-process RR
    print('No-cache single-process RR:')
    es_infs = []
    times = []
    time_1 = time.time()
    for S in list_S:
      time_start = time.time()
      # 调用computeRR函数计算S的期望影响值，并将结果添加到es_infs中
      es_infs.append(computeRR(graph, S, num_trial))
      times.append(time.time() - time_start)
    time_2 = time.time()
    for i in range(10):
      print(f'({len(list_S[i])}): {list_S[i]}; {times[i]:.2f} seconds; Score {es_infs[i]}')
    print(f'Total gross time: {time_2 - time_1:.2f} seconds')
    print(f'Total time: {sum(times):.2f} seconds')

    # multi-process MC
    print('Multi-process MC:')
    es_infs = []
    times = []
    time_1 = time.time()
    for S in list_S:
      time_start = time.time()
      with Pool(num_process) as p:
        es_infs.append(statistics.mean(p.map(workerMC, [[graph, S, num_trial // num_process] for _ in range(num_process)])))
      times.append(time.time() - time_start)
    time_2 = time.time()
    for i in range(10):
      print(f'({len(list_S[i])}): {list_S[i]}; {times[i]:.2f} seconds; Score {es_infs[i]}')
    print(f'Total gross time: {time_2 - time_1:.2f} seconds')
    print(f'Total time: {sum(times):.2f} seconds')
