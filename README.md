# K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3-3776AB)](https://www.python.org/)

## 作業描述

本次作業要實作 K-Nearest Neighbors Algorithm，可以用 Python 的 `csv` library 去讀寫 `.csv` 檔案，但**演算法的部分需手刻**，不可使用 `sklearn` 或其他現成的 library 建立。

本次作業分為以下步驟：

### 了解資料

下載資料集，理解題目的意義。
參閱各個 column（欄位名稱見 `data/train.csv` 的第一列，標籤 `Churn` 在 `data/train_gt.csv`），也可以分析與統計各個 column 的資料，思考如何處理。

### 前處理

由於有不同種的資料，在進行後續的模型預測之前，需要先將各種資料進行前處理，例如轉換成模型可以運算的型別。
這邊可以嘗試設計不同的前處理方式，來達到更高的準確度。

### 建立與訓練模型

按照課堂上所學，實作 K-Nearest Neighbors Algorithm，以 train split 的資料訓練，再對 validation 與 test split 進行預測。

### 評估與優化

利用 validation split 的資料進行預測與評分，想辦法提升準確度，例如調整模型的參數或是嘗試加上特殊的前處理方式。

## 設計思路

資料集為電信公司的客戶資料（性別、合約類型、網路服務、月費等 19 個欄位），目標是預測客戶是否流失（`Churn`）。模型使用其中除了 `TotalCharges` 以外的 18 個欄位。

| 步驟 | 做法 |
|------|------|
| **缺失值** | 數值欄位以平均值、類別欄位以眾數填補 |
| **編碼** | Yes／No 轉為 1／0；「無電話／網路服務」這類第三種狀態轉為 -1；網路類型（光纖 2、DSL 1、無 0）、合約長度（月約 0、一年 1、兩年 2）與付款方式轉為整數 |
| **正規化** | `tenure`、`MonthlyCharges` 以 min-max 縮放到 0～1，避免數值範圍大的欄位主導距離 |
| **距離** | 歐幾里得距離，計算上述 18 個欄位 |
| **預測** | 取距離最近的 k = 11 個訓練樣本，以多數決決定類別 |

## 實作結果

以 `data/val.csv` 驗證（k = 11）的準確率為 74.5%（748 筆答對 557 筆），可用下方的指令重現。

## 專案結構

```
knn/
├── src/
│   ├── knn.py           # KNN 演算法主程式
│   └── eval.py          # 評測準確率工具
├── data/                # 資料集
│   ├── train.csv        # 訓練集
│   ├── train_gt.csv     # 訓練集標籤
│   ├── val.csv          # 驗證集
│   └── val_gt.csv       # 驗證集標籤
├── .gitignore
└── README.md
```

## 執行方式

不需安裝其他套件（只使用 Python 標準函式庫）。

```bash
# 執行 KNN 預測（輸出 train_processed.csv、val_pred.csv 到目前目錄）
python src/knn.py

# 評測準確率（參數順序：標準答案、預測結果）
python src/eval.py data/val_gt.csv val_pred.csv
```

將測試集 `test.csv` 放進 `data/` 後執行，會一併輸出 `test_pred.csv`。
