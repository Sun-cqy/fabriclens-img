import os
import pandas as pd
import glob
from tqdm import tqdm

# 获取当前工作目录的绝对路径
BASE_DIR = os.path.abspath(os.getcwd())

def convert_to_absolute_path(file_path):
    """将CSV文件中的相对路径转换为绝对路径"""
    print(f"处理文件: {file_path}")
    
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 检查是否存在original_path和processed_path列
    if 'original_path' in df.columns:
        # 将相对路径转换为绝对路径
        df['original_path'] = df['original_path'].apply(
            lambda path: os.path.join(BASE_DIR, path) if not os.path.isabs(path) else path
        )
        print(f"  - 已转换'original_path'列")
    
    if 'processed_path' in df.columns:
        # 将相对路径转换为绝对路径
        df['processed_path'] = df['processed_path'].apply(
            lambda path: os.path.join(BASE_DIR, path) if not os.path.isabs(path) else path
        )
        print(f"  - 已转换'processed_path'列")
    
    # 保存回原文件
    df.to_csv(file_path, index=False)
    print(f"  - 已保存文件: {file_path}")
    
    return len(df)

def main():
    # 查找所有匹配的CSV文件
    csv_files = glob.glob("*_processed.csv")
    
    if not csv_files:
        print("未发现需要处理的CSV文件")
        return
    
    print(f"找到以下需要处理的CSV文件:")
    for file in csv_files:
        print(f"  - {file}")
    
    print("\n开始转换路径...")
    total_records = 0
    
    # 处理每个CSV文件
    for file in tqdm(csv_files):
        records = convert_to_absolute_path(file)
        total_records += records
    
    print(f"\n转换完成! 共处理了 {len(csv_files)} 个文件，{total_records} 条记录。")
    print(f"所有路径已转换为以下基础目录的绝对路径:\n{BASE_DIR}")

if __name__ == "__main__":
    main() 