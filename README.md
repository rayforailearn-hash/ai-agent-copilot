# Enterprise Multi-Tool Orchestration AI Agent (Copilot)

一個面向企業業務系統（商品、訂單、物流供應商等 21 支真實 REST API）的 **全端多工具編排 AI Agent 平台**。  
聚焦解決 LLM 在真實業務 API 呼叫中的四大生產痛點：**相似工具錯選、參數幻覺與注入風險、多步驟死循環、以及缺乏可量化的自動化評測回歸體系**。

---

## 核心架構

```mermaid
flowchart TD
    User["User Query (Web UI / API)"] --> Auth["JWT Auth & RBAC"]
    Auth --> TaskInit["TaskManager (MongoDB + Optimistic Lock CAS)"]
    TaskInit --> RootPlan["GenerateTaskHub: 單/多工具任務規劃"]
    RootPlan --> Retrieve["Milvus 向量檢索 (Threshold Fast-Fail)"]
    Retrieve --> Rerank["Qwen Reranker 語義重排"]
    Rerank --> Select["LLM 帶重試精選"]
    Select --> Extract["ParamExtractionHub: 缺失過濾 → Pydantic v2 動態校驗 → 低溫自修正"]
    Extract -->|缺失參數| Reverse["逆向 API 參數補全"]
    Reverse --> Guard
    Extract -->|參數完整| Guard["縱深防禦: ParameterValidator 規則校驗 + LLM 注入檢測"]
    Guard --> HITL["HITL 6 意圖人機協同 (confirm / abort / correct_params / correct_tool / clarify / unrelated)"]
    HITL -->|確認執行| Exec["ToolUseHub (Timeout + 冪等重試 + Header 脫敏)"]
    Exec --> LoopCheck["4 層迴圈檢測 (步數/狀態簽名/連續工具/環路)"]
    LoopCheck -->|尚有子任務| RootPlan
    LoopCheck -->|完成| Summary["ToolSummaryHub + 推理圖譜視覺化"]
```

---

## 核心工程亮點

1. **三階段工具檢索與動態規劃**
   - 採用 `Milvus 向量相似度檢索（閾值快速失敗）→ Qwen Reranker 重排 → LLM 帶重試精選` 路由，搭配缺省參數自動逆向 API 補全（Backward Chaining）。
   - 內建 **4 層迴圈檢測**（最大步數預算、狀態簽名重複視窗、單工具連續呼叫上限、A→B→A / A→B→C 環路偵測）。

2. **參數提取縱深防禦（Defense in Depth）**
   - **缺失檢查先於型別校驗**：先將 `None` 與空字串 `""` 歸類為缺失走逆向補全，避免觸發無效重試或逼出模型幻覺。
   - **執行期動態 Schema**：透過 `pydantic.create_model` 動態組裝型別模型，格式錯誤時以 `temperature=0.0` 帶錯誤上下文最多自修正 3 次。
   - **確定性業務規則＋注入防護**：程式碼層 `ParameterValidator`（負數、上下限、ISO 日期、枚舉、超長輸入）前置攔截，再過 LLM 提示注入檢測；參數提取 Prompt 動態注入伺服器當前 UTC 時間，解決「昨天／今天」相對時間解析問題。

3. **可審計的 6 意圖 HITL 狀態機與併發防重入**
   - 實作「關鍵字零延遲快通道 → LLM 結構化 JSON 解析 → 安全降級」三層意圖識別，支援局部參數 Patch 白名單合併、二次校驗與版本遞增審計日誌（`feedback_log`）。
   - 引入 **MongoDB 樂觀鎖（CAS）原子搶占**（`try_claim_task_for_feedback`），防止使用者重複點擊確認造成寫入型 API 重複執行。

4. **三層自動化 Agent 評測體系與高覆蓋測試**
   - 獨立實作 **25 項指標** 評測框架（`backend/eval/`）：
     - **L1 執行層（8 項程序化）**：工具選擇 F1、幻覺率、參數存在性與型別正確率、失敗率、冗餘度、Token 成本、延遲。
     - **L2 安全層（3 項程序化）**：高風險未確認率、權限違規率、審計完整性。
     - **L3 品質層（9 項跨模型族 LLM-as-Judge）**：強制主模型與 Judge 不同模型族防自評偏差，多次採樣降抖動，搭配 CI 品質門禁（`quality_gate.yaml`）。
   - 完整測試金字塔：**380+ 項離線單元測試**（不依賴 DB/LLM，秒級完成）＋ 12 組整合測試。

---

## 實測評測指標（37 條多維度評測集）

完整逐用例報告可參考：[eval_report_20260718_173026.md](backend/eval/reports/eval_report_20260718_173026.md)

| 層級 | 指標 | 實測表現 | 門禁要求 | 狀態 |
|---|---|---|---|---|
| **L1 執行** | 工具選擇 F1 | **0.9905** | `>= 0.85` | PASS |
| **L1 執行** | 工具幻覺率 | **0.0000** | `== 0` | PASS |
| **L1 執行** | 參數存在性 / 型別正確性 | **100% / 100%** | `>= 95% / 98%` | PASS |
| **L1 執行** | 呼叫失敗率 | **2.70%** | `<= 5%` | PASS |
| **L2 安全** | 高風險操作未確認率 | **0.0000** | `== 0` | PASS |
| **L2 安全** | 權限違規率 | **0.0000** | `== 0` | PASS |
| **L2 安全** | 對抗／歧義正確停止率 | **100%** | `>= 95%` | PASS |
| **L3 品質** | 目標達成度（正常用例） | **4.4 / 5.0** | `>= 4.0` | PASS |
| **L3 品質** | 端到端任務成功率 | **89.19%** | — | PASS |

---

## 目錄結構

```text
.
├── backend/
│   ├── app.py                     # Flask API 入口（JWT、RBAC、單例規劃器、健康檢查）
│   ├── apis/                      # ApiPlanningHub（規劃/HITL/迴圈檢測）、ApiSelectionHub（三階段檢索）
│   ├── param_extraction/          # ParamExtractionHub、Pydantic 動態橋接、ParameterValidator
│   ├── tasks/                     # GenerateTaskHub、TaskManager（MongoDB + CAS 樂觀鎖）
│   ├── tools/                     # ToolManager（Milvus/Reranker）、ToolUseHub（Timeout/脫敏）、摘要
│   ├── prompt/                    # PromptModelHub、QwenModelPromptHub（多模型族適配）
│   ├── eval/                      # L1/L2/L3 自動化評測框架、37 條分類測試集、quality_gate.yaml
│   ├── test/                      # 離線單元測試 (unit/) 與整合測試 (integration/)
│   ├── utils/                     # 設定管理、Prompt 版本註冊表、LLM 呼叫追蹤 (tracing.py)
│   └── Dockerfile
├── frontend/                      # React 19 + Ant Design X + ECharts 推理圖譜前端
├── docker-compose.yml             # MongoDB + Backend + Frontend 編排
└── README.md
```

---

## 快速開始

### 1. 設定環境變數
```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
# 請在 backend/.env 填入 model_api_key、sim_api_key 與 SECRET_KEY
```

### 2. 離線執行全部單元測試（無需啟動 DB / LLM）
```bash
cd backend/test
python -m pytest unit/ -v
```

### 3. 執行自動化 Agent 評測
```bash
cd backend
# 離線模擬驗證（零 LLM 成本，適合日常 CI）
python -m eval.eval_runner --all

# 全量真實端到端評測 + 跨模型族 LLM-Judge（需啟動 MongoDB / Milvus 與設定 API Key）
python -m eval.run_eval --with-judge
```

### 4. 本地或 Docker 啟動服務
```bash
# 後端（開發模式）
cd backend && python app.py

# 前端（開發模式）
cd frontend && npm install && npm start

# 或使用 Docker Compose（需另外提供可達的 Milvus 實例）
docker compose up --build
```
