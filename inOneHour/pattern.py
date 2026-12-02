
import torch

'''creation from desire shape, when u know the shape you need but
dosnt know the value yet. 
'''

shape = (2, 3)

ones = torch.ones(shape) 
zeros = torch.zeros(shape)
random= torch.rand(shape) #rendom values

print(f"Rendom Tensor : \n{random}\n")


'''creation by mimicing anoyher tensor, you need new tensor with the exact 
shape and type as another tensor'''

template = torch.tensor([[1, 2, 3], [4, 5, 6]])

#create a new tensor with the same properties 
rand_like = torch.rand_like(template, dtype=torch.float)
print(f"Random like Tensor : \n{rand_like}\n")
print(f"Template Tensor : {template}\n")
