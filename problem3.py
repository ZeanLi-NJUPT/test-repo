import torch

def function(a):
    return 3 * (a ** 3) + 2 * (a ** 2) + a + 5

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(-1.0, requires_grad=True)
y1 = function(x1)
y2 = function(x2)

y1.backward()
y2.backward()

print(x1.grad.item())
print(x2.grad.item())