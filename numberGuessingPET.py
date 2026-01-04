import torch 
import torch.nn as nn
import torch.optim as optim

myNumber = 666


x = torch.arange(1000).unsqueeze(1).float() / 100
y = torch.full_like(x, myNumber / 100) 

class guessNumber(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1,1)

    def forward(self, x):
        return self.layer(x)
    
model = guessNumber()
criterion = nn.MSELoss()
optimer = optim.SGD(model.parameters(), lr=0.001)


losses = [] 
for epoch in range(20000): #dont try this at home, messed up dont do 100000
    optimer.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimer.step()

    losses.append(loss.item())

    if epoch % 2000 == 0:
        print(f"\n Epoch {epoch}")

test_input = torch.tensor([[myNumber / 100]]).float()
predicted  = model(test_input).item() * 100

print(f"OUR PET GUESS: {predicted}, THE NUMBER: {myNumber}")

























