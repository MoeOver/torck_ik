# model.py

import torch.nn as nn
import torch.nn.functional as F

class IKNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(IKNet, self).__init__()

        # 定义网络层
        self.layer1 = nn.Linear(input_dim, 512)
        self.layer2 = nn.Linear(512, 512)
        self.layer3 = nn.Linear(512, 256)
        self.output_layer = nn.Linear(256, output_dim)
        
        self.dropout = nn.Dropout(0.1) # 可选，用于防止过拟合

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        x = F.relu(self.layer3(x))
        # 输出层不需要激活函数，因为我们要回归的是连续的关节角度值
        out = self.output_layer(x)
        return out