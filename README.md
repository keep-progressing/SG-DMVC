#  **Semantics-Guided Disentangled Multi-View Clustering**(SG-DMVC)
This is the official PyTorch implementation of Semantics-Guided Disentangled Multi-View Clustering. 

### Source code list: 

```shell
SG-DMVC-Github
├── 1.logs_clustering # 聚类任务的日志与图像文件
├── 2.imgs_clustering 
├── dataset # 数据集存放目录
├── utils # 辅助功能的工具包
│ ├── dataloader.py # 数据集加载与预处理
│ ├── Logger.py # log文档打印
│ ├── metric.py # 评价指标计算
│ ├── plot.py # 绘制评价指标表格和图像
├── clustering.py # 多视图聚类主程序
├── loss.py # 损失函数（部分）定义
├── models.py # 模型定义
└── external # 外部库
```

## 1. Dataset
It can be got from: https://github.com/wangsiwei2010/awesome-multi-view-clustering

## 2. Run
To run the **multi-view clustering** task, use the following command:

```shell
python clustering.py
```

## 3. Configuration

This section defines file‑storage paths for logs, visual outputs and datasets, specifies the training computation device, configures core training‑related hyperparameters including training epochs and learning rate, and implements dataset preprocessing functions for simulating misaligned views, randomly missing views and view‑wise noise corruption.

```py
parser.add_argument('--logs_path', default='1.logs_clustering', type=str, help='Path to save logs')
parser.add_argument('--imgs_path', default='2.imgs_clustering', type=str, help='Path to save imgs')
parser.add_argument('--folder_path', default='dataset', type=str, help='Dataset folder path')
parser.add_argument('--do_plot', default=True, type=bool, help='Whether to plot the results')
parser.add_argument('--device', default='cuda:0', type=str, help='Device to use for training')
parser.add_argument('--train_epoch', default=500, type=int, help='Number of training epochs') 
parser.add_argument('--eval_interval', default=10, type=int, help='Interval for evaluation')
parser.add_argument('--seed', default=42, type=int, help='Random seed for initialization')
parser.add_argument('--lr', default=0.001, type=float, help='Learning rate for optimizer')
parser.add_argument('--feature_dim', default=128, type=int, help='Feature dimensions')
parser.add_argument('--lambda_dis', default=0.01, type=float, help='Lambda for disentangle loss')
parser.add_argument('--lambda_topo', default=0.01, type=float, help='Lambda for topological contrast loss')
parser.add_argument('--pos_num', default=20, type=int, help='Positive sample number')
parser.add_argument('--do_contrast', default=True, type=bool, help='Whether to use contrastive loss')
parser.add_argument('--ratio_noise', default=0.0, type=float, help='Noise ratio')
parser.add_argument('--ratio_conflict', default=0.0, type=float, help='Conflict ratio')
parser.add_argument('--missing_ratio', default=0.0, type=float, help='Missing ratio')
```

## 4. User Guide

Our experimental runs were executed under PyTorch 1.13.1, CUDA 11.6 and Python 3.8.1 on an AMD Ryzen 9 5900HX CPU and an NVIDIA RTX 3080(16GB) GPU.


 **⚙️Requirements**

- python==3.8.1

- pytorch==1.13.1
  
- numpy==1.21.6

- scikit-learn==1.0

- scipy==1.10.1
