# A5 图像分类与神经网络实验平台

这是一个基于 Streamlit 的交互式课程实验项目，统一实现了以下四个模块：

1. `HOG + Bag of Words + SVM` 图像分类示例
2. 神经网络反向传播演示示例
3. `LeNet-5` 风格 CNN 的训练与测试
4. 不同深度预训练 `ResNet` 的性能对比

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 页面功能

- `实验总览`：介绍四个实验模块和使用方式
- `HOG + BoW + SVM`：传统视觉特征与机器学习分类流程
- `反向传播演示`：手写两层神经网络的前向、反向与训练曲线
- `CNN 训练与测试`：LeNet-5 在手写数字上的训练与测试
- `预训练 ResNet 对比`：ResNet18 / ResNet34 / ResNet50 的迁移学习比较

## 数据与依赖说明

- HOG、反向传播、LeNet 模块使用内置数据集，不需要额外下载
- ResNet 对比优先复用本地 `../A4实验/data/` 中的 `CIFAR-10`
- 如果本地没有 CIFAR-10，程序会自动下载到当前目录的 `data/`
- 预训练 ResNet 权重首次使用时可能需要联网下载
- 为了适配 Streamlit Community Cloud，OpenCV 依赖使用 `opencv-python-headless`

## 适配 Streamlit Community Cloud

这个仓库已经补齐了 Community Cloud 部署所需的基础文件：

- `app.py`
  Streamlit 入口文件，部署时把它填为 `Main file path`
- `requirements.txt`
  Python 依赖声明，Community Cloud 会自动安装
- `.streamlit/config.toml`
  Streamlit 配置文件，已适配云端运行

## 部署步骤

1. 把当前目录完整上传到 GitHub 仓库根目录
2. 打开 `https://share.streamlit.io/`
3. 使用 GitHub 账号登录 Streamlit Community Cloud
4. 点击 `Create app`
5. 选择你的仓库、分支，并把 `Main file path` 填为 `app.py`
6. 点击 `Deploy`

部署完成后，平台会生成一个 `https://xxx.streamlit.app` 的公开地址，其他人可以直接通过 URL 访问。

## 部署时建议

- 如果你在 Community Cloud 上首次运行 `ResNet` 页面，启动会比其他页面慢，因为需要下载预训练权重
- 如果云端资源较紧张，优先先测试 `ResNet18`，再逐步增加 `ResNet34` 和 `ResNet50`
- 如果部署失败，先查看日志里是否是预训练权重下载超时或内存不足

## 代码结构

- `app.py`：Streamlit 前端页面与交互逻辑
- `vision_lab.py`：实验算法、模型训练和可视化函数
- `requirements.txt`：项目依赖
- `.streamlit/config.toml`：云端运行配置
