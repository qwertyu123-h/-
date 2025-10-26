import torch 
from torch.utils.data import Dataset
import numpy as np
import os
import scipy.sparse as sp

class CoraDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        """
        初始化数据集
        :param data_dir: Cora数据集存储目录
        :param mode: 数据集模式，可选'train'、'val'、'test'
        """
        self.data_dir = data_dir
        self.mode = mode
        self.features, self.labels, self.adj, self.indices = self._load_data()

    def _load_data(self):
        # 加载特征矩阵
        features = np.loadtxt(os.path.join(self.data_dir, 'cora.features'), dtype=np.float32)
        # 加载标签（节点类别）
        labels = np.loadtxt(os.path.join(self.data_dir, 'cora.labels'), dtype=np.int64)
        # 加载邻接矩阵（稀疏格式）
        adj = sp.load_npz(os.path.join(self.data_dir, 'cora.adj.npz'))
        # 加载划分好的索引（训练、验证、测试）
        indices = np.load(os.path.join(self.data_dir, f'cora_{self.mode}_indices.npy'))
        return features, labels, adj, indices

    def __len__(self):
        """返回当前模式下的样本数量"""
        return len(self.indices)

    def __getitem__(self, idx):
        """根据索引获取单个样本（特征、标签、邻接矩阵切片）"""
        node_idx = self.indices[idx]
        feature = torch.tensor(self.features[node_idx], dtype=torch.float32)
        label = torch.tensor(self.labels[node_idx], dtype=torch.long)
        # 邻接矩阵可根据需求处理（如转成稀疏张量或 dense 张量）
        adj_slice = self.adj[node_idx].todense()  # 此处为示例，实际可按需调整
        adj_tensor = torch.tensor(adj_slice, dtype=torch.float32)
        return feature, label, adj_tensor
    
    import numpy as np

# 加载cora.content文件（假设路径为'cora/cora.content'）
content = np.loadtxt('cora/cora.content', dtype=str)

# 提取节点ID、特征、标签
node_ids = content[:, 0].astype(int)
features = content[:, 1:-1].astype(float)  # 特征部分
labels_str = content[:, -1]  # 原始标签是字符串

# 标签编码（将字符串映射为整数）
unique_labels = np.unique(labels_str)
label2idx = {label: i for i, label in enumerate(unique_labels)}
labels = np.array([label2idx[label] for label in labels_str], dtype=int)

# 保存特征和标签
np.savetxt('cora/cora.features', features, fmt='%.6f')
np.savetxt('cora/cora.labels', labels, fmt='%d')

import scipy.sparse as sp

# 加载cora.cites文件（假设路径为'cora_data/cora.cites'）
cites = np.loadtxt('cora/cora.cites', dtype=int)

# 构建稀疏邻接矩阵（假设节点ID是连续的，若不是需先映射）
num_nodes = len(node_ids)
adj = sp.csr_matrix(
    (np.ones(len(features)), (features[:, 0], features[:, 1])),
    shape=(num_nodes, num_nodes)
)
# 转换为无向图（对称矩阵）
adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

# 保存邻接矩阵
sp.save_npz('cora/cora.adj.npz', adj)


import pandas as pd
dataroot ='./cora'
#content = pd.read_csv(f'{dataroot}/cora.content',sep='\t')
#print(content)
    
cites = pd.read_csv(f'{dataroot}/cora.cites',sep='\t')
print(cites)
print("与考核2区分一下，重新存")
