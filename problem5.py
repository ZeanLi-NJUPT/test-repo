import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(8,16)
        self.layer_2 = nn.Linear(16, 1)

    def forward(self,x):
        x = F.relu(self.layer_1(x))
        x = F.relu(self.layer_2(x))
        return x

model = MLP()

x = torch.randn(4,8)

result = model(x)
print(result)