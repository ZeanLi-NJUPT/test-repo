import torch
import torch.nn as nn

N = nn.Linear(4,3)
print(N.weight.shape)
print(N.bias.shape)

x = torch.randn(2, 4)
result_O = N(x)
result_M =  x @ N.weight.T + N.bias

print(torch.allclose(result_O, result_M))
print(sum(p.numel() for p in N.parameters()))