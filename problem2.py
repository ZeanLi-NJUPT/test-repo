import torch

x = torch.arange(12)
x_p = x.reshape(2,2,3)
print(x_p.shape)
print(x_p)
x_p = x.reshape(-1)
print(x_p.shape)
print(x_p)
x_p = x.reshape(3,4)
print(x_p.shape)
print(x_p)

x_p = x_p.transpose(1,0)
print(x_p)
x_a = x_p.contiguous()
x_b = x_a.view(2,6)
print(x_b)