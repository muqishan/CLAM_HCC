import numpy as np
import openslide
from sklearn.decomposition import PCA
import pickle
import os
import random
from tqdm import tqdm
def load_image_from_svs(image_path, level=0, resize_factor=0.2):
    """
    从SVS文件加载整张图像（最大分辨率），并进行尺寸缩放（降采样）。
    :param image_path: .svs 文件路径
    :param level: 缩放级别
    :param resize_factor: 图像缩放比例
    :return: 读取并缩放后的RGB图像
    """
    slide = openslide.OpenSlide(image_path)
    img = slide.read_region((0, 0), level, slide.dimensions)  # 读取整张图像
    img = np.array(img)[:, :, :3]  # 只取RGB通道
    
    # 调整图像尺寸，避免内存溢出
    new_width = int(img.shape[1] * resize_factor)
    new_height = int(img.shape[0] * resize_factor)
    img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    
    return img_resized

def compute_pca_parameters(image_paths, level, resize_factor=0.2):
    """
    计算多个切片的PCA参数，支持图像缩放（降采样）
    :param image_paths: 图像文件路径列表
    :param level: 缩放级别，默认读取最大分辨率
    :param resize_factor: 图像缩放比例
    """
    pca_models = []  # 用于保存每张切片的PCA模型
    all_pca_results = []  # 用于存储所有切片的PCA结果
    
    # 计算每张图像的PCA
    for img_path in tqdm(image_paths):
        # print(f"正在处理图像: {img_path}")
        img = load_image_from_svs(img_path, level, resize_factor)
        img_od = img.astype(np.float32) / 255.0
        img_od = -np.log10(img_od + 1e-6)  # 转换到光密度空间
        img_flat = img_od.reshape(-1, 3)
        
        pca = PCA(n_components=3)
        pca.fit(img_flat)
        pca_models.append(pca)
        all_pca_results.append(pca.transform(img_flat))

    # 计算所有切片的PCA结果的平均值，作为目标模板
    target_template = np.mean(np.vstack(all_pca_results), axis=0)
    
    # 将PCA模型和目标模板保存到文件
    save_dir = 'vahadane'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 保存PCA模型和目标模板
    with open(os.path.join(save_dir, 'pca_models.pkl'), 'wb') as f:
        pickle.dump(pca_models, f)
    
    np.save(os.path.join(save_dir, 'target_template.npy'), target_template)

    print("PCA模型和目标模板已保存！")
    
# 使用文件夹中的图像路径进行批处理
import cv2  # 导入cv2库进行图像缩放
image_dir = '/datasets2/lizhiyong/colon/colon20x20240908'  # 根据实际路径调整
image_paths = [os.path.join(image_dir, i) for i in os.listdir(image_dir) if i.endswith('.svs')]  # 只读取.svs文件
random.shuffle(image_paths)
image_paths = image_paths[:200]
compute_pca_parameters(image_paths, level=2, resize_factor=0.2)  # 使用level=0读取整个图像并缩小为原始尺寸的20%
