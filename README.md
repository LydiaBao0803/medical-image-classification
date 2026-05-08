# Medical Image Classification for Lung and Colon Cancer Detection

## Overview
This project applies deep learning to classify histopathological images into five tissue categories — colon adenocarcinoma, colon benign tissue, lung adenocarcinoma, lung benign tissue, and lung squamous cell carcinoma. A custom CNN with optional Squeeze-and-Excitation (SE) attention blocks was built and fine-tuned using the MobileNetV2 architecture, achieving **~97.7% validation accuracy** on the LC25000 dataset.

## Key Skills Demonstrated
- Deep learning model design and training with TensorFlow/Keras
- Transfer learning with MobileNetV2 pretrained weights
- Implementation of Squeeze-and-Excitation (SE) attention mechanism
- Medical image preprocessing, augmentation pipeline, and multi-class stratified splitting
- Training loop design with checkpointing and time-based logging
- Model performance evaluation and comparison across configurations

## Methods & Tools
- **Language**: Python
- **Libraries**: TensorFlow 2.x, Keras, scikit-learn, pandas, NumPy
- **Techniques**: CNN, transfer learning (MobileNetV2), SE attention blocks, data augmentation (rotation, zoom, horizontal flip), categorical cross-entropy, Adam optimizer

## Dataset
The **LC25000 Lung and Colon Cancer Histopathological Image Dataset** — 25,000 color histopathological images (224×224 px) across 5 classes: colon adenocarcinoma, colon benign tissue, lung adenocarcinoma, lung benign tissue, and lung squamous cell carcinoma. Split: 70% train / 15% validation / 15% test.

## Results
- Best validation accuracy: **~97.7%** (5 epochs, MobileNetV2 backbone)
- Configurations tested: CNN with filters [32, 64, 128], dropout = 0.5, with/without SE blocks
- Training with SE block: ~5,632 sec; baseline CNN: ~12,634 sec; MobileNetV2 fine-tuning: ~1,265 sec

## File Structure
```
Codes/
├── data_processing.py        # Image loading, augmentation, train/val/test split
├── model.py                  # CNN architecture (SE block), training loop, model saving
├── evaluate.py               # Model evaluation utilities
├── training_log.txt          # Training run history (config + time)
├── training_history_*.json   # Per-epoch accuracy and loss for each run
├── mobilenet_model_*.h5      # Saved MobileNetV2 model weights
└── data_visualization.ipynb  # Exploratory data analysis and result visualization
```

## How to Run
1. Download the LC25000 dataset and set `DATA_DIR` in `data_processing.py` to your local path.
2. Install dependencies: `pip install tensorflow scikit-learn pandas`
3. Train the model: `python model.py`
4. Evaluate: open `test.ipynb` or run `python evaluate.py`

---

# 肺癌与结肠癌医学图像深度学习分类

## 项目简介
本项目使用深度学习对肺部和结肠的病理组织图像进行五分类识别，类别包括结肠腺癌、结肠正常组织、肺腺癌、肺正常组织和肺鳞状细胞癌。基于 MobileNetV2 迁移学习框架，并探索了 Squeeze-and-Excitation (SE) 注意力机制的效果，验证集准确率达到约 **97.7%**。

## 使用技术
- **语言**：Python
- **主要库**：TensorFlow 2.x、Keras、scikit-learn、pandas、NumPy
- **核心方法**：CNN 搭建、MobileNetV2 迁移学习、SE 注意力块、数据增强（旋转/缩放/翻转）、Adam 优化器

## 数据集
LC25000 肺癌与结肠癌病理图像数据集，共 25,000 张 224×224 彩色图像，5 个类别。按 70% / 15% / 15% 进行分层划分为训练集、验证集和测试集。

## 主要结果
- 最佳验证准确率：约 **97.7%**（MobileNetV2 骨干网络，5 个 epoch）
- 对比了有无 SE 注意力块的 CNN 配置
- MobileNetV2 训练耗时最短（约 1265 秒），效果最优

## 文件说明
- `data_processing.py`：图像加载、数据增强、数据集划分
- `model.py`：CNN 网络结构（含 SE 模块）、训练流程、模型保存
- `evaluate.py`：模型评估工具
- `training_log.txt`：训练记录（配置参数与耗时）
- `training_history_*.json`：每次训练的 epoch 准确率与损失
- `mobilenet_model_*.h5`：保存的模型权重文件
- `data_visualization.ipynb`：数据探索与结果可视化

## 运行方法
1. 下载 LC25000 数据集，并在 `data_processing.py` 中设置 `DATA_DIR` 为本地路径
2. 安装依赖：`pip install tensorflow scikit-learn pandas`
3. 训练模型：`python model.py`
4. 评估：打开 `test.ipynb` 或运行 `python evaluate.py`
