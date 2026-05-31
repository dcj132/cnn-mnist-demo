# 导入深度学习相关库
import torch
# 导入神经网络模块，用于搭建网络层
import torch.nn as nn
# 导入优化器模块，用于参数更新
import torch.optim as optim
# 导入数据集与图像预处理工具
from torchvision import datasets, transforms
# 导入数据加载器，实现分批读取数据
from torch.utils.data import DataLoader
# 导入绘图库，用于可视化损失曲线
import matplotlib.pyplot as plt

# 解决matplotlib中文乱码、负号显示异常问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 超参数与设备配置 =====================
# 自动判断设备，优先使用GPU，无GPU则使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

batch_size = 64       # 每一批次加载的样本数量
learning_rate = 1e-3  # 模型学习率，控制权重更新步长
epochs = 5            # 数据集整体迭代训练的轮数

# 定义数据预处理组合操作
transform = transforms.Compose([
    transforms.ToTensor(),                     # 将图像转为张量格式，像素值归一化至[0,1]
    transforms.Normalize((0.1307,), (0.3081,)) # 基于MNIST数据集均值、标准差做标准化
])

# ===================== 2. 加载MNIST数据集（数据预处理模块） =====================
# 加载训练集，自动下载数据
train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
# 加载测试集
test_dataset = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

# 训练集加载器，打乱数据顺序，分批输入模型
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# 测试集加载器，无需打乱数据
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ===================== 3. 定义CNN网络模型 =====================
class SimpleCNN(nn.Module):
    # 网络层初始化
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 第一个卷积层：输入通道1(灰度图)，输出通道16，卷积核3×3，补边1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()  # 非线性激活函数
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 2×2最大池化，特征降维

        # 第二个卷积层：输入通道16，输出通道32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        # 全连接层1：将二维特征图展平后映射为128维特征
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        # 全连接层2：输出10维结果，对应0-9十个数字分类
        self.fc2 = nn.Linear(128, 10)

    # 前向传播，定义数据在网络中的流动路径
    def forward(self, x):
        out = self.pool1(self.relu1(self.conv1(x)))
        out = self.pool2(self.relu2(self.conv2(out)))
        out = out.view(out.size(0), -1)  # 把多维特征图展平为一维向量
        out = self.relu3(self.fc1(out))
        out = self.fc2(out)
        return out

# 实例化模型，并加载至对应设备
model = SimpleCNN().to(device)
# 定义交叉熵损失函数，适用于多分类任务
criterion = nn.CrossEntropyLoss()
# 定义Adam优化器，更新网络参数
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ===================== 4. 训练函数（模型训练模块） =====================
def train():
    model.train()  # 切换为训练模式
    train_loss_list = []  # 存储每一轮的平均损失，用于后续绘图
    for epoch in range(epochs):
        running_loss = 0.0
        # 遍历每一个数据批次
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()    # 清空历史梯度，防止梯度累积
            outputs = model(images)  # 前向传播，得到预测结果
            loss = criterion(outputs, labels)  # 计算预测值与真实标签的损失
            loss.backward()           # 反向传播，计算各参数梯度
            optimizer.step()         # 根据梯度更新网络权重

            running_loss += loss.item()

        # 计算当前轮次的平均损失
        avg_loss = running_loss / len(train_loader)
        train_loss_list.append(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}], 训练损失: {avg_loss:.4f}")
    return train_loss_list

# ===================== 5. 测试函数，评估模型准确率 =====================
def test():
    model.eval()  # 切换为评估模式
    correct = 0   # 统计预测正确的样本数
    total = 0     # 统计总样本数
    with torch.no_grad():  # 关闭梯度计算，提升运行速度
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # 选取预测概率最大的类别作为最终结果
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(f"测试集准确率: {acc:.2f} %")
    return acc

# ===================== 6. 可视化函数（结果可视化模块） =====================
def plot_loss(loss_data):
    plt.figure(figsize=(8, 4))
    # 绘制损失曲线
    plt.plot(range(1, len(loss_data)+1), loss_data, marker='o', color='r')
    plt.title('CNN 训练损失曲线')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)  # 显示网格线
    plt.show()

# ===================== 7. 程序入口，执行完整流程 =====================
if __name__ == "__main__":
    loss_record = train()   # 执行训练
    test()                  # 执行测试评估
    plot_loss(loss_record)  # 绘制损失曲线
    torch.save(model.state_dict(), "cnn_mnist_model.pth")  # 保存训练好的模型权重
    print("模型已保存为 cnn_mnist_model.pth")