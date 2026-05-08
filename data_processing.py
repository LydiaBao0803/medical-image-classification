import os
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 设置数据集路径
DATA_DIR = "../lung_colon_image_set"

# 解析数据集路径
def load_image_paths(data_dir):
    filepaths = []
    labels = []

    # 第一层：找到 `colon_image_sets` 和 `lung_image_sets`
    category_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]

    for category in category_folders:
        category_path = os.path.join(data_dir, category)  # 如 `/lung_colon_image_set/colon_image_sets`
        
        # 第二层：找到具体的类别（如 `colon_aca`、`lung_n`）
        class_folders = [f for f in os.listdir(category_path) if os.path.isdir(os.path.join(category_path, f))]

        for class_name in class_folders:
            class_path = os.path.join(category_path, class_name)  # 如 `/lung_colon_image_set/colon_image_sets/colon_aca`
            
            # 读取该类别下的所有图像文件
            filelist = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            for file in filelist:
                filepaths.append(os.path.join(class_path, file))

                # 统一类别名称
                label_map = {
                    "colon_aca": "Colon Adenocarcinoma",
                    "colon_n": "Colon Benign Tissue",
                    "lung_aca": "Lung Adenocarcinoma",
                    "lung_n": "Lung Benign Tissue",
                    "lung_scc": "Lung Squamous Cell Carcinoma"
                }
                labels.append(label_map.get(class_name, "Unknown"))  # 预防未知类别

    return pd.DataFrame({"filepaths": filepaths, "labels": labels})

# 数据预处理 & 生成数据加载器
def get_data_generators(data_dir=DATA_DIR, img_size=(224, 224), batch_size=64, test_size=0.3, valid_size=0.15):
    df = load_image_paths(data_dir)
    df = df[df["filepaths"].apply(lambda x: not x.endswith(".DS_Store"))]
    print(f"数据集总样本数: {len(df)}")

    # 数据划分
    train_df, temp_df = train_test_split(df, test_size=test_size, stratify=df["labels"], random_state=123)
    valid_df, test_df = train_test_split(temp_df, test_size=valid_size / test_size, stratify=temp_df["labels"], random_state=123)

    print(f"训练集: {len(train_df)}, 验证集: {len(valid_df)}, 测试集: {len(test_df)}")

    # 数据增强（仅对训练集）
    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, zoom_range=0.2, horizontal_flip=True)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # 生成数据加载器
    train_generator = train_datagen.flow_from_dataframe(
        train_df, x_col="filepaths", y_col="labels",
        target_size=img_size, class_mode="categorical",
        color_mode="rgb", batch_size=batch_size, shuffle=True)

    valid_generator = test_datagen.flow_from_dataframe(
        valid_df, x_col="filepaths", y_col="labels",
        target_size=img_size, class_mode="categorical",
        color_mode="rgb", batch_size=batch_size, shuffle=True)

    test_generator = test_datagen.flow_from_dataframe(
        test_df, x_col="filepaths", y_col="labels",
        target_size=img_size, class_mode="categorical",
        color_mode="rgb", batch_size=batch_size, shuffle=False)

    return train_generator, valid_generator, test_generator

if __name__ == "__main__":
    train_gen, valid_gen, test_gen = get_data_generators()
    print(f"训练集批次数: {len(train_gen)}, 验证集批次数: {len(valid_gen)}, 测试集批次数: {len(test_gen)}")