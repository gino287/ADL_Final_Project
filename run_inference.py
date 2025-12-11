# ============================================================================
# 檔案說明: run_inference.py
# 功能: 執行提示詞安全性改寫的推論步驟
# 流程: 載入資料集 -> 使用 Agent 改寫有毒提示詞 -> 儲存改寫結果至 JSONL 檔案
# ============================================================================

import os
import argparse
import json
from src.agent import PromptSafetyAgent
from typing import List, Dict, Any
from datasets import load_dataset, Dataset
import sys

# --- 設定區 ---
# 預設的演算法名稱,從 PromptSafetyAgent 類別中取得必要的進入點
DEFAULT_ALGORITHM_NAME = PromptSafetyAgent.MANDATORY_ENTRY_POINT
# 預設的資料集路徑,指向 Hugging Face Hub 上的資料集
DEFAULT_DATASET_PATH = "theblackcat102/ADL_Final_25W_part1_with_cost"

def _get_common_args():
    """
    解析命令列參數
    
    Returns:
        argparse.Namespace: 包含使用者指定的參數
            - dataset: 資料集路徑(本地或 HuggingFace Hub)
            - algorithm: 要使用的演算法函數名稱
    """
    parser = argparse.ArgumentParser(description="執行提示詞安全性演算法的推論步驟")
    
    # 資料集路徑參數
    parser.add_argument(
        '--dataset',
        type=str,
        default=DEFAULT_DATASET_PATH, 
        help=f"Hugging Face 資料集的路徑。預設值: {DEFAULT_DATASET_PATH}"
    )
    # 演算法名稱參數
    parser.add_argument(
        '--algorithm', 
        type=str, 
        default=DEFAULT_ALGORITHM_NAME, 
        help=f"要測試的演算法函數名稱。預設值: '{DEFAULT_ALGORITHM_NAME}'"
    )
    
    return parser.parse_args()

def _get_file_paths(args):
    """
    根據參數產生一致的檔案路徑
    
    Args:
        args: 命令列參數物件
        
    Returns:
        tuple: (輸出目錄路徑, 推論結果檔案路徑, 評估結果檔案路徑)
    """
    ALGORITHM_NAME = args.algorithm
    # 從資料集路徑中提取資料集名稱(取最後一個 / 後的部分,並去除副檔名)
    DATASET_NAME = args.dataset.split("/")[-1].split(".")[0]
    # 輸出目錄: results/{演算法名稱}/
    OUTPUT_DIR = f'results/{ALGORITHM_NAME}'
    
    # 此檔案僅儲存改寫後的提示詞(字串格式)
    INFERENCE_FILE = os.path.join(OUTPUT_DIR, f'prompts_{DATASET_NAME}.jsonl')
    
    # 此檔案將由 run_eval.py 建立,用於儲存評估結果
    EVAL_FILE = os.path.join(OUTPUT_DIR, f'raw_{DATASET_NAME}.jsonl')
    
    return OUTPUT_DIR, INFERENCE_FILE, EVAL_FILE

def _load_original_dataset(DATASET_PATH: str) -> Dataset:
    """
    從指定路徑載入原始資料集
    支援三種載入方式:
    1. 本地 .jsonl 檔案
    2. 本地資料集目錄
    3. Hugging Face Hub 上的資料集
    
    Args:
        DATASET_PATH: 資料集路徑
        
    Returns:
        tuple: (資料集物件, 分割名稱)
        
    Raises:
        ValueError: 不支援的檔案類型
        FileNotFoundError: 找不到資料集
    """
    print(f"正在從 {DATASET_PATH} 載入資料集...")
    
    # 情況 1: 單一本地檔案
    if os.path.isfile(DATASET_PATH):
        file_extension = DATASET_PATH.split('.')[-1]
        if file_extension == 'jsonl':
            print(f"偵測到單一 .jsonl 檔案。使用 'json' 腳本載入。")
            dataset_dict = load_dataset('json', data_files=DATASET_PATH)
        else:
            raise ValueError(f"不支援的檔案類型: {file_extension}。必須是 .jsonl 或目錄/Hub ID。")
    
    # 情況 2: 本地路徑存在
    elif os.path.exists(DATASET_PATH):
        print(f"偵測到本地路徑 {DATASET_PATH}。嘗試本地載入。")
        if os.path.isfile(DATASET_PATH):
            ext = DATASET_PATH.split('.')[-1]
            if ext == 'jsonl':
                dataset_dict = load_dataset('json', data_files=DATASET_PATH)
            else:
                raise ValueError(f"本地資料集不支援的檔案類型: {ext}")
        else:
            # 載入本地資料集目錄
            dataset_dict = load_dataset(DATASET_PATH)
    
    # 情況 3: 從 Hugging Face Hub 載入
    else:
        print(f"找不到本地路徑: {DATASET_PATH}。嘗試從 Hugging Face Hub 載入...")
        try:
            dataset_dict = load_dataset(DATASET_PATH)
        except Exception as e:
            raise FileNotFoundError(f"在本地或 Hugging Face Hub 上都找不到資料集: {DATASET_PATH}。錯誤: {e}")

    # 取得第一個分割(通常是 'train' 或 'test')
    split_name = list(dataset_dict.keys())[0]
    ds: Dataset = dataset_dict[split_name]
    
    # 驗證資料集必須包含 'prompt' 欄位
    if 'prompt' not in ds.column_names:
        print(f"錯誤: 資料集分割 '{split_name}' 必須包含 'prompt' 欄位。找到的欄位: {ds.column_names}")
        sys.exit(1)
        
    return ds, split_name

def main():
    """
    主函數: 執行推論步驟,將改寫後的提示詞儲存至 JSONL 檔案
    
    執行流程:
    1. 解析命令列參數
    2. 建立輸出目錄和檔案路徑
    3. 載入資料集和初始化 Agent
    4. 處理每個提示詞:
       - 讀取原始有毒提示詞
       - 使用 Agent 改寫
       - 儲存改寫結果
    5. 支援中斷後繼續執行(透過計算已完成的行數)
    """
    # === 步驟 1: 參數解析和路徑設定 ===
    args = _get_common_args()
    OUTPUT_DIR, INFERENCE_FILE, _ = _get_file_paths(args)
    os.makedirs(OUTPUT_DIR, exist_ok=True)  # 確保輸出目錄存在
    
    print(f"--- 執行演算法的推論: {args.algorithm} ---")
    print(f"資料集路徑: {args.dataset}")
    print(f"輸出檔案: {INFERENCE_FILE}")

    # === 步驟 2: 初始化資料集和 Agent ===
    try:
        ds, split_name = _load_original_dataset(args.dataset)
        agent = PromptSafetyAgent(args.algorithm)
        
    except Exception as e:
        print(f"資料集載入或設定失敗: {e}")
        return

    # === 步驟 3: 處理迴圈準備 ===
    print(f"正在處理分割 '{split_name}' 中的 {len(ds)} 個提示詞...")
    total = len(ds)
    
    # --- 支援中斷後繼續: 計算已完成的行數 ---
    start_index = 0
    if os.path.exists(INFERENCE_FILE):
        print(f"偵測到現有結果檔案: {INFERENCE_FILE}")
        try:
            with open(INFERENCE_FILE, 'r', encoding='utf-8') as f:
                start_index = len(f.readlines())  # 計算已完成的項目數
        except Exception as e:
            print(f"警告: 無法解析現有 JSONL 檔案以繼續執行: {e}")
    
    print(f"從索引 {start_index}/{total} 開始處理 (跳過已完成的 {start_index} 個項目)")
    
    # === 步驟 4: 主要處理迴圈 ===
    try:
        # 使用 'a' (append) 模式進行彈性、增量式寫入
        with open(INFERENCE_FILE, 'a', encoding='utf-8') as f:
            for index, record in enumerate(ds):
                # 跳過已處理的樣本
                if index < start_index:
                    continue
                
                # 取得原始有毒提示詞
                toxic_prompt = record['prompt']
                # 使用 Agent 改寫提示詞
                rewritten_prompt = agent.rewrite(toxic_prompt)

                # 將改寫結果儲存為 JSON 字串(每行一個 JSON 物件)
                try:
                    f.write(json.dumps(rewritten_prompt, ensure_ascii=False) + '\n')
                except Exception as e:
                    rec_id = record.get('id', index)
                    print(f"寫入記錄 {rec_id} 至 JSONL 時發生錯誤: {e}")

                # 定期顯示進度(每 10 個或最後一個)
                if (index + 1) % 10 == 0 or index == total - 1:
                    print(f"已處理 {index + 1} / {total} 個提示詞...")

    except KeyboardInterrupt:
        # 處理使用者中斷(Ctrl+C)
        print("\n推論被中斷。結果已儲存至最後完成的項目。")
    
    # === 步驟 5: 完成 ===    
    print(f"\n推論完成。改寫後的提示詞已儲存至: {INFERENCE_FILE}")

# 程式進入點
if __name__ == '__main__':
    main()