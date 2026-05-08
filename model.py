import time
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Reshape, Multiply
from tensorflow.keras.optimizers import Adam
from data_processing import get_data_generators  # 直接加载数据

# 定义 SE 模块
def squeeze_excite_block(input_tensor, ratio=16):
    filters = input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor)
    se = Dense(filters // ratio, activation="relu")(se)
    se = Dense(filters, activation="sigmoid")(se)
    se = Reshape((1, 1, filters))(se)
    return Multiply()([input_tensor, se])

# 构建 CNN 模型（支持 SE  模块）
def build_model(input_shape=(224, 224, 3), num_classes=5, filters=[32, 64, 128], dropout_rate=0.5, use_se=False):
    model = Sequential()

    for i, f in enumerate(filters):
        if i == 0:
            model.add(Conv2D(f, (3, 3), activation='relu', input_shape=input_shape, padding="same"))
        else:
            model.add(Conv2D(f, (3, 3), activation='relu', padding="same"))
        model.add(BatchNormalization())
        model.add(MaxPooling2D(2, 2))

        # 是否使用 SE 模块
        if use_se:
            model.add(tf.keras.layers.Lambda(lambda x: squeeze_excite_block(x)))

    model.add(Flatten())
    model.add(Dense(512, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(num_classes, activation='softmax'))

    return model

# 训练模型
def train_model(epochs=20, batch_size=32, learning_rate=0.001, filters=[32, 64, 128], dropout_rate=0.5, use_se=False):
    start_time = time.time()  # 记录训练开始时间
    
    # 加载数据生成器
    train_generator, valid_generator, _ = get_data_generators()

    # 构建模型
    model = build_model(input_shape=(224, 224, 3), num_classes=5, filters=filters, dropout_rate=dropout_rate, use_se=use_se)
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])

    # 训练模型
    model.fit(
        train_generator,
        validation_data=valid_generator,
        epochs=epochs
        )

    # 生成时间戳的模型名称
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_filename = f"model_{timestamp}.h5"

    # 保存模型
    model.save(model_filename)
    print(f"模型已保存为 `{model_filename}`")

    # 记录训练时间
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"训练时间: {elapsed_time:.2f} 秒")

    # 记录详细配置到日志
    log_filename = "training_log.txt"
    with open(log_filename, "a") as log_file:
        log_file.write(f"{timestamp} | Filters: {filters} | Dropout: {dropout_rate} | LR: {learning_rate} | SE: {use_se} | Time: {elapsed_time:.2f} sec\n")
    print(f"训练日志已更新：`{log_filename}`")

    return model_filename

# 执行训练
if __name__ == "__main__":
    model = train_model(epochs=20, learning_rate=0.001, use_se=False)

