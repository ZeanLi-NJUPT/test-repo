import torch

a = [1, 2, 3, 4, 5]
print(a)
b = torch.tensor(a)
print(b.dtype)
print(b.shape)
c = b.tolist()
print(c)
