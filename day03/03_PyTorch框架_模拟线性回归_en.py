import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch import optim
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
import sys
sys.stdout.reconfigure(encoding='utf-8')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# 1. Create sample data for linear regression
def create_dataset():
    x, y, coef = make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,
        bias=14.5,
        random_state=3
    )

    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    return x, y, coef


# 2. Model training
def train(x, y, coef):
    # 1. Create dataset and dataloader
    datasets = TensorDataset(x, y)
    dataloader = DataLoader(datasets, batch_size=16, shuffle=True)

    # 2. Create linear regression model
    model = nn.Linear(1, 1)

    # 3. Create loss function
    criterion = nn.MSELoss()

    # 4. Create optimizer
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # 5. Training
    epochs, loss_list, total_loss, train_samples = 100, [], 0.0, 0

    for epoch in range(epochs):
        for train_x, train_y in dataloader:
            y_pred = model(train_x)
            loss = criterion(y_pred, train_y.reshape(-1, 1))
            total_loss += loss.item()
            train_samples += 1

            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()

        loss_list.append(total_loss / train_samples)
        print(f'Epoch: {epoch + 1}, Avg Loss: {total_loss / train_samples}')

    # 6. Print training results
    print(f'{epochs} epochs avg loss: {loss_list}')
    print(f'Model params, weight: {model.weight}, bias: {model.bias}')

    # 7. Plot loss curve
    plt.plot(range(epochs), loss_list)
    plt.title('Loss Curve')
    plt.grid()
    plt.show()

    # 8. Plot prediction vs true values
    plt.scatter(x, y)
    y_pred = torch.tensor(data=[v * model.weight + model.bias for v in x])
    y_true = torch.tensor(data=[v * coef + 14.5 for v in x])
    plt.plot(x, y_pred, color='red', label='Prediction')
    plt.plot(x, y_true, color='green', label='True')
    plt.legend()
    plt.grid()
    plt.show()


# 3. Run
if __name__ == '__main__':
    x, y, coef = create_dataset()
    train(x, y, coef)
