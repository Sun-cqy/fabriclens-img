#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import shutil
from sklearn.model_selection import GroupShuffleSplit
import random
import albumentations as A
import logging
import glob

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置路径
BASE_DIR = os.getcwd()
# 基础预处理输出目录
BASIC_OUTPUT_DIR = os.path.join(BASE_DIR, 'processed_basic')
BASIC_TRAIN_DIR = os.path.join(BASIC_OUTPUT_DIR, 'train')
BASIC_VAL_DIR = os.path.join(BASIC_OUTPUT_DIR, 'val')
BASIC_TEST_DIR = os.path.join(BASIC_OUTPUT_DIR, 'test')

# 高级预处理输出目录
ADVANCED_OUTPUT_DIR = os.path.join(BASE_DIR, 'processed_advanced')
ADVANCED_TRAIN_DIR = os.path.join(ADVANCED_OUTPUT_DIR, 'train')
ADVANCED_VAL_DIR = os.path.join(ADVANCED_OUTPUT_DIR, 'val')
ADVANCED_TEST_DIR = os.path.join(ADVANCED_OUTPUT_DIR, 'test')

# 原始图像目录
SOURCE_DIRS = [os.path.join(BASE_DIR, str(i)) for i in range(11, 19)]

# 创建输出目录
os.makedirs(BASIC_OUTPUT_DIR, exist_ok=True)
os.makedirs(BASIC_TRAIN_DIR, exist_ok=True)
os.makedirs(BASIC_VAL_DIR, exist_ok=True)
os.makedirs(BASIC_TEST_DIR, exist_ok=True)

os.makedirs(ADVANCED_OUTPUT_DIR, exist_ok=True)
os.makedirs(ADVANCED_TRAIN_DIR, exist_ok=True)
os.makedirs(ADVANCED_VAL_DIR, exist_ok=True)
os.makedirs(ADVANCED_TEST_DIR, exist_ok=True)

# 从fabriclens.csv加载数据
def load_dataset():
    try:
        file_path = 'fabriclens.csv'
        df = pd.read_csv(file_path)
        logger.info(f"成功加载文件 '{file_path}'，共有 {len(df)} 条记录。")
        logger.info(f"文件前5行内容：\n{df.head()}")
        return df
    except FileNotFoundError:
        logger.error(f"错误：找不到文件 'fabriclens.csv'。请确保文件名和路径正确。")
        return None
    except Exception as e:
        logger.error(f"加载文件时出错：{e}")
        logger.error("请检查文件格式是否确实是逗号分隔，并且第一行是表头。")
        return None

# 从文件夹中加载图像
def load_images_from_folders():
    all_images = []
    
    # 检查是否存在fabriclens.csv，存在则优先使用
    if os.path.exists('fabriclens.csv'):
        logger.info("发现fabriclens.csv文件，将使用其中的图像信息和标签")
        return load_dataset()
    
    logger.info("从文件夹11-18加载图像...")
    
    # 从文件夹11-18加载所有图像
    for cid1_dir in tqdm(SOURCE_DIRS, desc="加载图像"):
        cid1 = os.path.basename(cid1_dir)
        
        if not os.path.exists(cid1_dir):
            logger.warning(f"目录 {cid1_dir} 不存在，跳过")
            continue
            
        # 遍历二级目录 (cid2)
        for cid2_dir in os.listdir(cid1_dir):
            cid2_path = os.path.join(cid1_dir, cid2_dir)
            
            if not os.path.isdir(cid2_path):
                continue
                
            # 遍历三级目录 (leafCid)
            for leaf_dir in os.listdir(cid2_path):
                leaf_path = os.path.join(cid2_path, leaf_dir)
                
                if not os.path.isdir(leaf_path):
                    continue
                    
                # 获取图像
                for img_file in os.listdir(leaf_path):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        img_path = os.path.join(leaf_path, img_file)
                        
                        # 从文件名提取spuId (假设前8位为spuId)
                        # 如果无法提取，则使用目录结构作为替代
                        try:
                            img_id = int(os.path.splitext(img_file)[0])
                            spuId = img_id % 1000  # 简单方式：使用ID的前三位作为spuId
                        except ValueError:
                            # 如果无法从文件名提取ID，使用目录名组合
                            spuId = int(f"{cid1}{cid2_dir}{leaf_dir}"[-8:])
                            img_id = spuId * 100 + random.randint(0, 99)
                        
                        all_images.append({
                            'imgId': img_id,
                            'spuId': spuId,
                            'cid1': int(cid1),
                            'cid2': int(cid2_dir),
                            'leafCid': int(leaf_dir),
                            'imgPath': img_path
                        })
    
    # 转换为DataFrame
    df = pd.DataFrame(all_images)
    
    # 基于文件名去重
    df = df.drop_duplicates(subset=['imgId'])
    
    logger.info(f"共找到 {len(df)} 张唯一图像")
    
    # 保存到文件以便后续使用
    df.to_csv('extracted_images.csv', index=False)
    logger.info("已将提取的图像信息保存到 extracted_images.csv")
    
    return df

# 划分数据集
def split_dataset(df):
    # 定义划分比例
    test_size = 0.15
    val_size_relative = test_size / (1 - test_size)
    
    # 按照cid1分层分组划分
    # 创建空的数据集容器
    df_train = pd.DataFrame(columns=df.columns)
    df_val = pd.DataFrame(columns=df.columns)
    df_test = pd.DataFrame(columns=df.columns)
    
    # 对每个cid1分别进行划分
    for cid1 in sorted(df['cid1'].unique()):
        # 获取当前cid1的所有数据
        df_cid1 = df[df['cid1'] == cid1].copy()
        # 获取当前cid1下的所有unique spuId
        unique_spuids = df_cid1['spuId'].unique()
        n_spuids = len(unique_spuids)
        
        if n_spuids < 3:
            logger.warning(f"警告：cid1={cid1}下的spuId数量过少（{n_spuids}个），可能影响划分质量。")
        
        # 1) 分离测试集
        if n_spuids > 1:
            splitter_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
            train_val_spuids_idx, test_spuids_idx = next(splitter_test.split(X=unique_spuids, groups=unique_spuids))
            train_val_spuids = unique_spuids[train_val_spuids_idx]
            test_spuids = unique_spuids[test_spuids_idx]
            
            df_cid1_train_val = df_cid1[df_cid1['spuId'].isin(train_val_spuids)].copy()
            df_cid1_test = df_cid1[df_cid1['spuId'].isin(test_spuids)].copy()
            
            # 2) 分离验证集
            unique_train_val_spuids = df_cid1_train_val['spuId'].unique()
            
            if len(unique_train_val_spuids) > 1:
                splitter_val = GroupShuffleSplit(n_splits=1, test_size=val_size_relative, random_state=42)
                train_spuids_idx, val_spuids_idx = next(splitter_val.split(X=unique_train_val_spuids, groups=unique_train_val_spuids))
                train_spuids = unique_train_val_spuids[train_spuids_idx]
                val_spuids = unique_train_val_spuids[val_spuids_idx]
                
                df_cid1_train = df_cid1_train_val[df_cid1_train_val['spuId'].isin(train_spuids)].copy()
                df_cid1_val = df_cid1_train_val[df_cid1_train_val['spuId'].isin(val_spuids)].copy()
            else:
                # 如果spuId数量不足，全部归入训练集
                df_cid1_train = df_cid1_train_val
                df_cid1_val = pd.DataFrame(columns=df.columns)
        else:
            # 如果该cid1下只有一个spuId，全部归入训练集
            df_cid1_train = df_cid1
            df_cid1_val = pd.DataFrame(columns=df.columns)
            df_cid1_test = pd.DataFrame(columns=df.columns)
        
        # 将当前cid1的划分结果添加到总数据集
        df_train = pd.concat([df_train, df_cid1_train])
        df_val = pd.concat([df_val, df_cid1_val])
        df_test = pd.concat([df_test, df_cid1_test])
    
    # 输出划分结果
    logger.info("\n数据集划分结果:")
    logger.info(f"训练集 (Train) 大小: {len(df_train)} 行, {len(df_train['spuId'].unique())} 个 spuId")
    logger.info(f"验证集 (Validation) 大小: {len(df_val)} 行, {len(df_val['spuId'].unique())} 个 spuId")
    logger.info(f"测试集 (Test) 大小: {len(df_test)} 行, {len(df_test['spuId'].unique())} 个 spuId")
    
    return df_train, df_val, df_test

# 基础预处理函数 - 调整图像大小为224x224
def basic_preprocess(img_path, output_path, target_size=(224, 224)):
    try:
        # 创建输出目录（如果不存在）
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 读取图像
        img = Image.open(img_path).convert('RGB')
        
        # 调整大小
        img_resized = img.resize(target_size, Image.LANCZOS)
        
        # 保存处理后的图像
        img_resized.save(output_path)
        
        return True
    except Exception as e:
        logger.error(f"处理图像 {img_path} 时出错: {str(e)}")
        return False

# 高级预处理函数 - 调整大小 + 归一化 + 数据增强
def advanced_preprocess(img_path, output_path, target_size=(224, 224), apply_augmentation=False):
    try:
        # 创建输出目录（如果不存在）
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 读取图像
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 定义增强变换
        if apply_augmentation:
            transform = A.Compose([
                A.Resize(height=target_size[0], width=target_size[1]),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
                ], p=0.5),
                A.OneOf([
                    A.RandomRotate90(),
                    A.HorizontalFlip(),
                ], p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            # 仅调整大小和归一化，不做数据增强
            transform = A.Compose([
                A.Resize(height=target_size[0], width=target_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        
        # 应用变换
        transformed = transform(image=img)
        img_processed = transformed['image']
        
        # 将归一化后的图像转回0-255范围用于保存
        img_to_save = ((img_processed * np.array([0.229, 0.224, 0.225]) + 
                       np.array([0.485, 0.456, 0.406])) * 255).astype(np.uint8)
        
        # 保存处理后的图像
        cv2.imwrite(output_path, cv2.cvtColor(img_to_save, cv2.COLOR_RGB2BGR))
        
        return True
    except Exception as e:
        logger.error(f"高级处理图像 {img_path} 时出错: {str(e)}")
        return False

# 处理图像并创建CSV
def process_and_create_csv(df, dataset_name, basic_output_dir, advanced_output_dir, apply_augmentation=False):
    basic_processed_data = []
    advanced_processed_data = []
    
    logger.info(f"开始处理{dataset_name}集...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # 获取图像路径
        img_path = row['imgPath']
        img_id = row['imgId']
        spu_id = row['spuId']
        
        # 处理Windows路径
        if isinstance(img_path, str) and '\\' in img_path:
            # 如果路径包含D:\fabriclens-img，移除它（使用相对路径）
            if 'D:\\fabriclens-img\\' in img_path:
                img_path = img_path.replace('D:\\fabriclens-img\\', '')
            img_path = img_path.replace('\\', '/')
        
        # 确保img_path是字符串
        if not isinstance(img_path, str):
            logger.warning(f"跳过ID为{img_id}的图像，路径不是字符串: {img_path}")
            continue
        
        # 构建绝对路径
        if os.path.isabs(img_path):
            abs_img_path = img_path
        else:
            abs_img_path = os.path.join(BASE_DIR, img_path)
        
        # 如果原始路径不存在，尝试直接从文件夹查找
        if not os.path.exists(abs_img_path):
            logger.warning(f"找不到图像: {abs_img_path}，尝试查找替代路径")
            # 尝试使用cid1/cid2/leafCid/imgId构建路径
            alternative_path = os.path.join(
                BASE_DIR, 
                str(row['cid1']), 
                f"{row['cid2']:04d}", 
                f"{row['leafCid']:06d}", 
                f"{img_id}.jpg"
            )
            if os.path.exists(alternative_path):
                abs_img_path = alternative_path
                logger.info(f"找到替代路径: {alternative_path}")
            else:
                # 尝试查找任何匹配imgId的文件
                pattern = os.path.join(BASE_DIR, "**", f"*{img_id}*.jpg")
                matches = glob.glob(pattern, recursive=True)
                if matches:
                    abs_img_path = matches[0]
                    logger.info(f"找到替代路径: {abs_img_path}")
                else:
                    logger.error(f"无法找到图像 {img_id} 的任何匹配文件，跳过")
                    continue
        
        # 为输出构建目录结构
        rel_output_structure = f"{row['cid1']}/{row['cid2']}/{row['leafCid']}"
        
        # 生成输出文件名
        output_filename = f"{img_id}.jpg"
        
        # 基础预处理输出路径
        basic_output_path = os.path.join(basic_output_dir, rel_output_structure, output_filename)
        
        # 高级预处理输出路径
        advanced_output_path = os.path.join(advanced_output_dir, rel_output_structure, output_filename)
        
        # 进行基础预处理
        basic_success = basic_preprocess(abs_img_path, basic_output_path)
        
        # 进行高级预处理
        advanced_success = advanced_preprocess(abs_img_path, advanced_output_path, apply_augmentation=(apply_augmentation and dataset_name == 'train'))
        
        # 记录处理结果
        if basic_success:
            basic_processed_data.append({
                'imgId': img_id,
                'spuId': spu_id,
                'original_path': img_path if isinstance(img_path, str) else str(abs_img_path),
                'processed_path': os.path.relpath(basic_output_path, BASE_DIR),
                'cid1': row['cid1'],
                'cid2': row['cid2'],
                'leafCid': row['leafCid']
            })
        
        if advanced_success:
            advanced_processed_data.append({
                'imgId': img_id,
                'spuId': spu_id,
                'original_path': img_path if isinstance(img_path, str) else str(abs_img_path),
                'processed_path': os.path.relpath(advanced_output_path, BASE_DIR),
                'cid1': row['cid1'],
                'cid2': row['cid2'],
                'leafCid': row['leafCid']
            })
    
    # 创建DataFrame并保存为CSV
    basic_df = pd.DataFrame(basic_processed_data)
    basic_csv_path = f'basic_{dataset_name}_processed.csv'
    basic_df.to_csv(basic_csv_path, index=False)
    logger.info(f"已保存基础处理的{dataset_name}数据到 {basic_csv_path}, 共{len(basic_df)}张图像")
    
    advanced_df = pd.DataFrame(advanced_processed_data)
    advanced_csv_path = f'advanced_{dataset_name}_processed.csv'
    advanced_df.to_csv(advanced_csv_path, index=False)
    logger.info(f"已保存高级处理的{dataset_name}数据到 {advanced_csv_path}, 共{len(advanced_df)}张图像")
    
    return basic_df, advanced_df

# 主函数
def main():
    # 1. 加载数据集 (从文件夹或csv)
    if os.path.exists('fabriclens.csv'):
        df = load_dataset()
    else:
        df = load_images_from_folders()
        
    if df is None or len(df) == 0:
        logger.error("未找到有效的图像数据，退出程序")
        return
    
    # 2. 划分数据集
    df_train, df_val, df_test = split_dataset(df)
    
    # 3. 保存原始划分的CSV文件
    df_train.to_csv('train_set.csv', index=False)
    df_val.to_csv('validation_set.csv', index=False)
    df_test.to_csv('test_set.csv', index=False)
    logger.info("已保存原始划分的数据集CSV文件")
    
    # 4. 处理图像并创建CSV
    logger.info("\n开始进行基础和高级预处理...")
    
    # 处理训练集 (对训练集应用数据增强)
    basic_train, advanced_train = process_and_create_csv(df_train, 'train', BASIC_TRAIN_DIR, ADVANCED_TRAIN_DIR, apply_augmentation=True)
    
    # 处理验证集 (不应用数据增强)
    basic_val, advanced_val = process_and_create_csv(df_val, 'val', BASIC_VAL_DIR, ADVANCED_VAL_DIR, apply_augmentation=False)
    
    # 处理测试集 (不应用数据增强)
    basic_test, advanced_test = process_and_create_csv(df_test, 'test', BASIC_TEST_DIR, ADVANCED_TEST_DIR, apply_augmentation=False)
    
    # 5. 保存汇总信息
    summary = {
        'basic_train_count': len(basic_train),
        'basic_val_count': len(basic_val),
        'basic_test_count': len(basic_test),
        'basic_total_count': len(basic_train) + len(basic_val) + len(basic_test),
        'advanced_train_count': len(advanced_train),
        'advanced_val_count': len(advanced_val),
        'advanced_test_count': len(advanced_test),
        'advanced_total_count': len(advanced_train) + len(advanced_val) + len(advanced_test),
    }
    
    # 保存为JSON格式
    import json
    with open('preprocessing_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    logger.info("\n预处理完成!")
    logger.info(f"基础预处理 - 训练集: {len(basic_train)}张图像, 验证集: {len(basic_val)}张图像, 测试集: {len(basic_test)}张图像")
    logger.info(f"高级预处理 - 训练集: {len(advanced_train)}张图像, 验证集: {len(advanced_val)}张图像, 测试集: {len(advanced_test)}张图像")
    logger.info(f"处理后的基础图像保存在: {BASIC_OUTPUT_DIR}")
    logger.info(f"处理后的高级图像保存在: {ADVANCED_OUTPUT_DIR}")
    logger.info(f"摘要信息保存在: preprocessing_summary.json")

if __name__ == "__main__":
    main() 