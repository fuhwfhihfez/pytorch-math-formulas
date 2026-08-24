import torch
import torch.nn as nn

torch.manual_seed(232)

epochs = 25000

x = torch.arange(1, 250, .05, dtype=torch.float32)
y = 3 * x ** 3 - 2 * x ** 2 + 5

x_mean = x.mean()
x_std = x.std()

y_mean = y.mean()
y_std = y.std()

x = (x - x_mean) / x_std
y = (y - y_mean) / y_std

model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_function = nn.MSELoss()

for epoch in range(epochs):

    prediction = model(x.reshape((-1, 1)))

    loss = loss_function(prediction, y.reshape((-1, 1)))

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % (epochs // 10) == 0:
        print(f"Epoch {epoch} | Loss: {loss}")

test_x = torch.tensor([[250.]], dtype=torch.float32)
test_y = 3 * test_x ** 3 - 2 * test_x ** 2 + 5

test_x = (test_x - x_mean) / x_std

with torch.no_grad():
    prediction = model(test_x)

prediction_actual = prediction * y_std + y_mean

loss = loss_function(prediction_actual, test_y)

print(f"Prediction for 250: {prediction_actual.item()} | Loss: {loss.item()}")
print(f"Actual: {test_y.item()}")