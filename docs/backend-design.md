# 后端设计（第 1 步，待确认）

目标：把现有的 PDF 问答流程做成一个 HTTP 服务。上传一次 PDF，解析、切块和向量都存进数据库，之后每次提问只算问题本身。

本阶段**不做**：用户登录、Redis、PostgreSQL、多文档联合检索。

## 1. 现有代码里要先解决的问题

读完 `scripts/` 后，发现直接调用会有三个问题：

| 问题 | 位置 | 影响 |
| --- | --- | --- |
| 每次检索都重新加载模型 | `rerank_search.py` 的 `retrieve_candidates` 和 `rerank_candidates` 在函数里创建模型 | 每次提问多花几秒 |
| 每次提问都重算所有文本块的向量 | 同上，`passage_vectors` 每次都重新编码 | 文档越大越慢 |
| 函数只接受 JSON 文件路径 | `build_chunks`、`rerank_search`、`build_context`、`answer_question` | 数据在数据库里时没法直接用 |
| DeepSeek 超时和报错没有区分 | `call_deepseek` 把 HTTP 错误和连接失败都变成 `RuntimeError`，超时可能直接抛出 | 接口没法分别返回 502 和 504 |

**处理方式：** 先对 `scripts/` 做一次小重构（我来做），让这些函数可以接收已经加载好的模型、文本块列表和已经算好的向量。原来的命令行用法保持不变，55 个测试必须全部通过。

## 2. 代码放在哪里

```text
backend/
  main.py       FastAPI 应用、接口、启动时加载模型（lifespan）
  schemas.py    Pydantic 请求和响应模型
  db.py         建表、连接、所有 SQL
  pipeline.py   调用 scripts/ 里的解析、切块、检索、回答函数
tests/
  test_api.py   用 TestClient 测接口，模型和 DeepSeek 用假的
```

根目录已经有 Streamlit 的 `app.py`，所以入口叫 `backend/main.py`，避免重名。

## 3. 表结构（SQLite）

```sql
CREATE TABLE documents (
    id              INTEGER PRIMARY KEY,
    file_name       TEXT    NOT NULL,
    sha256          TEXT    NOT NULL UNIQUE,
    status          TEXT    NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error           TEXT,
    page_count      INTEGER,
    ocr_pages       INTEGER,
    embedding_model TEXT,
    created_at      TEXT    NOT NULL
);

CREATE TABLE chunks (
    id            INTEGER PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    text          TEXT    NOT NULL,
    page_range    TEXT,
    source_pages  TEXT    NOT NULL,  -- JSON 数组，例如 [3, 4]
    page_segments TEXT    NOT NULL,  -- JSON，引用页码要用
    embedding     BLOB    NOT NULL,  -- 384 个 float32，共 1536 字节
    UNIQUE (document_id, chunk_index)
);
```

设计理由：

- **`sha256 UNIQUE`：** 同一个 PDF 上传两次，直接返回已有的文档，不重复处理。`parse_pdf.py` 已经会算这个值。
- **`status`：** 处理要几十秒，所以上传时先存成 `processing`，后台做完改成 `ready` 或 `failed`。
- **`embedding_model`：** 记录向量是用哪个模型算的。以后换了模型，能发现旧向量不能再用。
- **`ON DELETE CASCADE`：** 删除文档时自动删除它的文本块。**注意：SQLite 默认不检查外键**，每次连接都要执行 `PRAGMA foreign_keys = ON`，否则级联删除不会生效。
- **`UNIQUE (document_id, chunk_index)`：** 防止重复写入，同时自带一个以 `document_id` 开头的索引，按文档查文本块时会用到它。
- **向量存成 BLOB：** 一个文档的向量一次查出来，在内存里转成 numpy 数组计算相似度。单文档几百个块，不需要向量数据库；以后做多文档检索再换 pgvector。
- **写入要放在一个事务里：** 所有文本块写完，再把状态改成 `ready`。中途出错就整体回滚，并把状态改成 `failed`，不会留下一半的数据。

## 4. 接口

| 方法和路径 | 作用 | 成功 | 失败 |
| --- | --- | --- | --- |
| `POST /documents` | 上传 PDF | `202` 新文档开始处理；`200` 文件已存在，返回已有文档 | `413` 文件太大，`415` 不是 PDF，`422` 没带文件 |
| `GET /documents` | 列出所有文档及各自的文本块数量 | `200` | — |
| `GET /documents/{id}` | 查看文档状态 | `200` | `404` |
| `POST /documents/{id}/questions` | 提问 | `200` | `404`，`409` 文档还没处理完或处理失败，`422` 参数不对，`502` DeepSeek 报错，`503` 没配置 API key，`504` DeepSeek 超时 |
| `DELETE /documents/{id}` | 删除文档 | `204` | `404`，`409` 正在处理中 |
| `GET /health` | 服务是否在运行，以及加载了哪两个模型，Docker 会用 | `200` | — |

### 上传：`POST /documents`

- 表单字段 `file`，类型为 `multipart/form-data`。
- 文件超过 20 MB 返回 `413`。文件开头不是 `%PDF-` 返回 `415`，只看扩展名不够。
- 返回：

```json
{ "id": 7, "file_name": "lecture.pdf", "status": "processing" }
```

- 后台任务按顺序执行：解析 → 切块 → 计算向量 → 在一个事务里写入 → 改为 `ready`。任何一步出错，都改为 `failed`，并把错误原因写进 `error`。
- 服务重启时，把还停在 `processing` 的文档改成 `failed`，因为它们的后台任务已经随进程丢失了。

### 列表：`GET /documents`

这个接口用来练习防 N+1：只用一条 SQL 查出所有文档和各自的文本块数量，不要先查文档、再循环逐个查数量。

```sql
SELECT d.id, d.file_name, d.status, d.page_count, COUNT(c.id) AS chunk_count
FROM documents AS d
LEFT JOIN chunks AS c ON c.document_id = d.id
GROUP BY d.id
ORDER BY d.id DESC;
```

用 `LEFT JOIN` 而不是 `JOIN`，是因为还在处理中的文档没有文本块，用 `JOIN` 会把它们漏掉。

### 状态：`GET /documents/{id}`

```json
{
  "id": 7,
  "file_name": "lecture.pdf",
  "status": "ready",
  "error": null,
  "page_count": 101,
  "ocr_pages": 0,
  "chunk_count": 19,
  "created_at": "2026-12-05T10:00:00+00:00"
}
```

### 提问：`POST /documents/{id}/questions`

请求：

```json
{ "question": "ADOPT 算法是否完备？", "top_k": 2, "candidate_k": 20 }
```

| 字段 | 规则 | 默认值 |
| --- | --- | --- |
| `question` | 去掉首尾空格后 1 到 1000 个字符 | 必填 |
| `top_k` | 1 到 5 | 2 |
| `candidate_k` | 1 到 50，且不能小于 `top_k` | 20 |

`top_k > candidate_k` 时返回 `422`，这条规则要用 Pydantic 的 `model_validator` 写。

响应：

```json
{
  "answer": "……[S1, page 64]",
  "sources": [
    {
      "source_id": "S1",
      "page_range": "61-70",
      "source_pages": [61, 62, 63, 64],
      "rerank_score": 3.21,
      "text": "……"
    }
  ],
  "citation_check": { "...": "沿用 check_citations 的结果" },
  "usage": { "prompt_tokens": 1200, "completion_tokens": 150 }
}
```

`sources` 为空时，说明没有找到足够的证据，`answer` 是固定的拒答文字，并且没有调用 DeepSeek。

### 删除：`DELETE /documents/{id}`

- 成功返回 `204`，没有响应体。
- 文档还在处理中时返回 `409`。否则后台任务会往一个已删除的文档里写文本块。

## 5. 运行方式

- **模型：** 在 `lifespan` 里加载一次，存在 `app.state`。模型加载完服务才开始接收请求，所以 `/health` 不需要“还在加载”的状态。测试时换成假模型，CI 不需要下载模型。
- **接口用 `def` 而不是 `async def`：** 模型计算和 DeepSeek 请求都是同步阻塞的。普通 `def` 会被 FastAPI 放进线程池执行，不会卡住其他请求。
- **配置：** API key、数据库路径、上传大小上限都从 `.env` 读取，不写死在代码里。
- **Python 版本：** CI 要同时跑 3.9 和 3.13，FastAPI 的版本要选两个都支持的，安装时确认。

## 6. 分工和顺序

1. **小重构 `scripts/`（我来做）：** 让函数可以接收模型、文本块和向量，并区分 DeepSeek 的超时和报错。完成标准：55 个测试全部通过，命令行用法不变。
2. **`db.py` 和 `schemas.py`（你来写，我审查）。**
3. **`main.py` 的上传和状态接口（你来写）：** 用 `/docs` 和 `curl -v` 测通 `202`、`200`、`404`、`413`、`415`。
4. **提问、列表和删除接口（你来写）。**
5. **`tests/test_api.py` 和 CI（一起做）。**
