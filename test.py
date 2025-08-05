import subprocess
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

base_cmd = [
    "python", "main.py",
    "--split_dir", "HALLMARK_ADIPOGENESIS",
    "--exp_code", "task_1_tumor_vs_normal",
    "--task", "task_1_tumor_vs_normal",
    "--log_data",
    "--data_root_dir", "."
]



model_configs = [
    ("1", "clam_sb", "small", "1e-4", "0.0001"),
    ("2", "clam_sb", "big", "1e-4", "0.0001"),
    ("3", "mil", "small", "1e-4", "0.0001"),
    ("4", "clam_sb", "small", "1e-3", "0.001"),
    ("5", "clam_sb", "big", "1e-3", "0.001"),
    ("6", "mil", "small", "1e-3", "0.001"),
]

features = [
    ("uni", "RESULTS_DIRECTORY/uni", "1024"),
    ("CTrans", "RESULTS_DIRECTORY/CTrans", "768"),
    ("resnet", "RESULTS_DIRECTORY/resnet", "1024"),
]



def run_training(basedir, feature_name, feature_dir, embed_dim, save_id, model_type, model_size, lr, reg, cuda_device):
    # cuda_device = "1" if feature_name == "resnet" else "0"
    results_dir = f"./result/{basedir}/{feature_name}/{save_id}"
    csv_path = f"label/{basedir}/{basedir}_train.csv"
    os.makedirs(results_dir, exist_ok=True)
    cmd = (
        f"CUDA_VISIBLE_DEVICES={cuda_device} "
        f"python main.py "
        f"--feature_dir {feature_dir} "
        f"--results_dir {results_dir} "
        f"--split_dir {basedir} "
        f"--exp_code task_1_tumor_vs_normal "
        f"--lr {lr} "
        f"--reg {reg} "
        f"--csv_path {csv_path} "
        f"--model_type {model_type} "
        f"--model_size {model_size} "
        f"--task task_1_tumor_vs_normal "
        f"--log_data "
        f"--data_root_dir . "
        f"--embed_dim {embed_dim}"

    )
    print(f"开始执行: {cmd}")
    # time.sleep(20)
    try:
        subprocess.run(cmd, shell=True, check=True)
        return f"成功: {basedir} - {feature_name} - {save_id}"
    except subprocess.CalledProcessError as e:
        return f"失败: {basedir}- {feature_name} - {save_id}, 错误: {e}"



if __name__ == '__main__':
    base_dir_list = [
        "HALLMARK_ADIPOGENESIS",
        "HALLMARK_CHOLESTEROL_HOMEOSTASIS",
        "HALLMARK_FATTY_ACID_METABOLISM",
        "HALLMARK_GLYCOLYSIS",
        "HP_ABNORMALITY_OF_AMINO_ACID_METABOLISM",
        "KEGG_PURINE_METABOLISM",
        "REACTOME_GLUTAMATE_AND_GLUTAMINE_METABOLISM",
    ]

    all_tasks = []
    cuda_device = "0"
    for base_dir in base_dir_list:
        for save_id, model_type, model_size, lr, reg in model_configs:
            for feature_name, feature_dir, embed_dim in features:
                all_tasks.append((base_dir, feature_name, feature_dir, embed_dim, save_id, model_type, model_size, lr, reg, cuda_device))
                cuda_device = "1"

        with ProcessPoolExecutor(max_workers=9) as executor:
            print(len(all_tasks))
            futures = [executor.submit(run_training, *task) for task in all_tasks]
            for future in as_completed(futures):
                print(future.result())

    print("所有训练任务已完成!")

    # CUDA_VISIBLE_DEVICES=0 python main.py --split_dir HALLMARK_ADIPOGENESIS --exp_code task_1_tumor_vs_normal --task task_1_tumor_vs_normal --log_data --data_root_dir . --feature_dir RESULTS_DIRECTORY/uni --results_dir ./result/HALLMARK_ADIPOGENESIS/uni/1 --csv_path label/HALLMARK_ADIPOGENESIS/HALLMARK_ADIPOGENESIS_train.csv --model_type clam_sb --model_size small --lr 1e-4 --reg 0.0001 --embed_dim 1024