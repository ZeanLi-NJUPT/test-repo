import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1,1)

    def forward(self,x):
        return self.layer(x)

X = torch.randn(100, 1)
y = 3 * X + 2 + 0.1 * torch.randn(100, 1)

model = Net()

DS = TensorDataset(X,y)
LD = DataLoader(DS,batch_size=16,shuffle=True)
Loss = nn.MSELoss()
Optimizer = optim.SGD(model.parameters(),lr=0.1)

for epoch in range(100):
    for batch_x, batch_y in LD:
        Optimizer.zero_grad()
        result = model(batch_x)
        loss = Loss(result,batch_y)

        loss.backward()

        Optimizer.step()

print("训练后的 weight (3.0):", model.layer.weight.item())
print("训练后的 bias   (2.0):", model.layer.bias.item())