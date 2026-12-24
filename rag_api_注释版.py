# -*- coding: utf-8 -*-
"""
EduRAG 问答系统后端接口（注释版 / 大白话逐行讲解）
=================================================================
这个文件干了啥（一句话）：
    搭一个 FastAPI 的 Web 服务，把"智能问答系统"暴露成一个个 HTTP 接口
    和 WebSocket 长连接，让前端网页能把用户的问题发进来、把答案取回去。

在整个项目里的位置：
    前端页面(index.html)  →  [本文件 rag_api.py 接口层]  →  核心问答引擎(main_plus.IntegratedQASystem)  →  MySQL/Redis/Milvus/RAG

面试/简历怎么讲这个文件：
    "这是 RAG 项目的 API 接入层，基于 FastAPI 异步框架。对高频问答走 REST 非流式接口，
     对需要大模型生成的长尾问题走 WebSocket 流式接口逐字吐 token，提升用户体验。"
=================================================================
"""

# ---------- 第 1 块：导包 ----------
import os, re, json, time, uuid, asyncio
# os      : 操作系统的功能，比如读环境变量、拼路径（这个文件里其实没怎么用到）
# re      : 正则表达式，用来做"用户说的是不是问候语"的模式匹配
# json    : JSON 序列化和反序列化，WebSocket 传的是文本，需要手动转成字典/转回文本
# time    : 计时用，记录"这次回答花了多少秒"
# uuid    : 生成全球唯一 ID，这里给每一段"会话(session)"发一个身份证
# asyncio : Python 的异步工具，这里主要用它的 sleep 来控制流式吐字的速度

from typing import Optional
# Optional[str] 意思是"这个参数可以是字符串，也可以不传(None)"，是给接口做类型标注

from pydantic import BaseModel
# Pydantic 的数据模型基类。FastAPI 靠它自动校验请求体、自动生成接口文档

from starlette.websockets import WebSocketDisconnect
# 当用户把网页关掉/断网时，WebSocket 会抛这个异常，我们要接住它，不能让服务崩

from fastapi.staticfiles import StaticFiles
# 用来托管静态文件（css/js/图片）。本文件里其实注释掉了没启用
from fastapi.middleware.cors import CORSMiddleware
# CORS 跨域中间件。前端域名和后端域名不一样时，不加它浏览器会拦你的请求
from fastapi.responses import FileResponse
# 直接把一个磁盘上的文件(比如 index.html)当响应返回给浏览器
from fastapi import FastAPI, WebSocket, HTTPException
# FastAPI   : 整个 Web 框架的主体
# WebSocket : 长连接类型，用于服务端往客户端持续推数据（流式回答）
# HTTPException : 出错时主动抛它，FastAPI 会自动转成对应状态码的错误响应

from base import Config
# 项目的统一配置(从 config.ini 读)，里面有数据库地址、有效学科列表等
from main_plus import IntegratedQASystem
# 核心引擎：真正把 MySQL + RAG + 大模型串起来做问答的那个类，本文件只是它的"门面/接口层"


# ---------- 第 2 块：创建应用实例 ----------
# todo 创建应用实例
app = FastAPI(
    title="问答系统API",                 # 打开 /docs 自动接口文档时显示的标题
    description="集成MySQL和RAG的智能问答系统"  # 文档里的描述文字
)
# 下面这三行是作者留下的知识点笔记（不执行）：
# django vs. java spring 【odoo】         # Django 是"大而全"框架，类比 Java 的 Spring，Odoo 是现成的ERP
# tornado vs. java spring + tomcat        # Tornado 自带异步服务器，类比 Spring+Tomcat 组合
# flask 就是 fastapi的同步版              # Flask 是同步阻塞的，FastAPI 天生异步(支持 async/await)


# ---------- 第 3 块：配置跨域 ----------
# 配置CORS跨域，允许前端访问
app.add_middleware(
    CORSMiddleware, # 允许跨域请求
    allow_origins=["*"],  # 允许全部域名访问，在生产环境中应该限制为特定域名
    allow_credentials=True, # 允许使用Cookie及HTTP Authorization
    allow_methods=["*"], # 允许任意HTTP方法(GET/POST/DELETE...)
    allow_headers=["*"], # 允许任意HTTP请求头
)
# 大白话：前后端分离开发时，前端跑在 5173、后端跑在 8000，域名/端口不同就是"跨域"。
# 这段配置等于告诉浏览器"随便连我，不设防"。⚠️ 生产环境要把 allow_origins 换成真实域名。


# ---------- 第 4 块：问候语规则 ----------
# 定义日常问候用语模式和回复
GREETING_PATTERNS = [
    # 一个列表，每个元素是"正则模式 + 对应固定回复"的小字典
    # 作用：用户如果只是打招呼，就别去调大模型了，直接秒回模板话，省钱又快
    {
        "pattern": r"^(你好|您好|hi|hello)",  # ^ 表示开头就匹配这几个词，| 是"或"
        "response": "你好！我是黑马程序员，专注于为学生答疑解惑，很高兴为你服务！"
    },
    {
        "pattern": r"^(你是谁|您是谁|你叫什么|你的名字|who are you)",
        "response": "我是黑马程序员，你的智能学习助手，致力于提供 IT 教育相关的解答！"
    },
    {
        "pattern": r"^(在吗|在不在|有人吗)",
        "response": "我在！我是黑马程序员，随时为你解答问题！"
    },
    {
        "pattern": r"^(干嘛呢|你在干嘛|做什么)",
        "response": "我正在待命，随时为你解答 IT 学习相关的问题！有什么我可以帮你的？"
    }
]

# 检查是否为日常问候用语并返回模板回复
def check_greeting(query: str) -> Optional[str]:
    # 输入用户问题，命中问候规则就返回那句模板话，没命中就返回 None
    query_text = query.strip()  # 去掉前后空格(还有开头的#号注释笔误，实际是strip空白)
    for pattern_info in GREETING_PATTERNS:  # 逐条比对上面那 4 个规则
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            # re.match：从字符串开头尝试匹配；IGNORECASE = 不区分大小写(HI 也能命中)
            return pattern_info["response"]  # 命中一条就直接返回对应回复，函数结束
    return None  # 全都没命中，说明用户问的是"真问题"，交给后面的问答引擎处理


# ---------- 第 5 块：请求/响应数据模型 ----------
# 定义请求模型
class QueryRequest(BaseModel):
    query: str                              # 用户的问题（必填）
    source_filter: Optional[str] = None     # 按学科过滤(如 ai/java)，可不填，默认 None
    session_id: Optional[str] = None        # 会话ID，用来串起多轮对话记忆，可不填

# 定义响应模型
class QueryResponse(BaseModel):
    answer: str              # 最终答案文本
    is_streaming: bool       # 这个答案是不是流式(WebSocket)返回的
    session_id: str          # 这次对话的会话ID
    processing_time: float   # 处理耗时(秒)，方便前端展示"本次回答用了0.8s"
# 注：QueryResponse 定义了但下面的接口大多直接 return 字典，没强制用它（写出来是为了文档/规范）


# ---------- 第 6 块：根路径（返回前端首页） ----------
# # 创建静态文件目录 / # 添加静态文件服务（这两段被作者注释掉了，改用下面的 FileResponse）
# 根路径重定向到index.html
@app.get("/")            # 浏览器访问网站根地址 http://xxx:8000/ 时触发
async def read_root(): # 视图函数
    return FileResponse("static/index.html")  # 直接把前端首页文件发给浏览器
# async def = 异步函数，FastAPI 里用 await 处理 IO 不阻塞，能扛更高并发


# ---------- 第 7 块：初始化核心引擎 ----------
# 创建全局QA系统实例
qa_system = IntegratedQASystem()
# 在模块加载时就 new 好一个问答引擎，后面所有接口共用它(单例思路)。
# 这样连数据库、加载 BM25 语料这些重活只做一次，不用每个请求都重建。


# ---------- 第 8 块：创建会话接口 ----------
# 创建新会话
@app.post("/api/create_session")   # 前端 POST 这个地址，向服务端要一个新的会话号
async def create_session():
    session_id = str(uuid.uuid4())  # 生成一个随机唯一ID当会话号
    return {"session_id": session_id} # 返回json字符串(FastAPI 自动把字典转 JSON)
# 大白话：一段连续对话需要一个"身份证号"，好把历史消息归到一起。这个接口就是发证的。

# 作者知识点笔记（不执行）：
# Restful API 是 http server 定义接口（请求方法+url）的一种方式（范式）
# get获取 post创建 put更新 delete删除        # REST 风格：用 HTTP 动词表达"增删改查"
# url路由地址表示 具体的被增删改查的对象
# json RPC 接口设计风格（范式）              # 另一种范式：动作写在请求体里，url 很朴素
# url /api/history
# POST请求 {'action': 'delete', 'session_id': 'xxxxx'}
# POST请求 {'action': 'get', 'session_id': 'xxxxx'}


# ---------- 第 9 块：查询历史消息 ----------
# 查询历史消息
@app.get("/api/history/{session_id}")   # 地址里带会话号，{} 是路径参数
async def get_history(session_id: str):
    try:
        # 调核心引擎，把这个会话之前的问答记录捞出来(通常存在 MySQL/Redis)
        history = qa_system._get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        # 出任何错 → 抛 HTTP 500，把错误原因带给前端
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")
# http://127.0.0.1:8000/api/history/573d7c10-9075-42bb-9ec7-6cb8c8563bb0  ← 调用示例


# ---------- 第 10 块：清除历史消息 ----------
# 清除历史消息
@app.delete("/api/history/{session_id}")   # DELETE 方法 = 删除语义
async def clear_history(session_id: str):
    success = qa_system._clear_session_history(session_id)  # 引擎执行清空，返回成功与否
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    else:
        raise HTTPException(status_code=500, detail="清除历史记录失败")


# ---------- 第 11 块：非流式查询接口（REST） ----------
# 非流式查询接口
@app.post("/api/query")   # 一次性把答案算完再整体返回(适合短答案/高频问答)
async def query(request: QueryRequest):   # request 会被 Pydantic 自动按模型校验解析
    start_time = time.time()  # 记录开始时间，最后算耗时用
    # 使用请求中的 session_id 或生成新 ID
    session_id = request.session_id or str(uuid.uuid4())  # 前端没传会话号就现场发一个
    # 检查是否为日常问候
    greeting_response = check_greeting(request.query)   # 先看是不是打招呼
    if greeting_response:
        # 返回问候回复
        return {   # 是打招呼 → 直接模板回复，根本不碰大模型，0 成本秒回
            "answer": greeting_response,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    # 执行 BM25 搜索
    # 用 BM25 算法在"MySQL高频问答对"里做相似度检索：
    #   answer     : 命中的标准答案(或空)
    #   need_rag   : True=没搜到可靠答案，需要走大模型RAG；False=高频库里已经搞定
    answer, need_rag = qa_system.bm25_search.search(request.query, threshold=0.85)  # 0.85是可信阈值
    if need_rag:
        # 需要 RAG，提示使用 WebSocket
        return {   # 这种长尾问题要逐字生成，REST 接口做不了，让前端改用 WebSocket
            "answer": "请使用WebSocket接口获取流式响应",
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    # 返回 MySQL 答案
    return {   # 高频库命中 → 把现成答案直接返回(快、稳、不花钱)
        "answer": answer,
        "is_streaming": False,
        "session_id": session_id,
        "processing_time": time.time() - start_time
    }
# 设计精髓：这就是项目课件里说的"存量库精准匹配 + 新增 RAG 兜底的混合落地模式"的接口体现。


# ---------- 第 12 块：流式查询接口（WebSocket） ----------
# 流式查询WebSocket接口
@app.websocket("/api/stream")   # WebSocket 长连接端点，用于大模型逐字回答
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()  # 接受 WebSocket 连接（握手，同意的信号）
    try:
        while True:   # 死循环：这条连接活着就一直监听，用户可连续发多个问题
            # 接收客户端消息
            data = await websocket.receive_text()   # 阻塞等前端发来的一段文本(异步等待)
            request_data = json.loads(data)  # 把收到的 JSON 文本解析成 Python 字典
            # 获取查询参数
            query = request_data.get("query")   # 用户问题
            source_filter = request_data.get("source_filter")  # 学科过滤(可无)
            session_id = request_data.get("session_id", str(uuid.uuid4()))  # 没给就现生成
            start_time = time.time()  # 记录开始时间
            # 发送开始标志
            # 先判断连接还在不在(client_state==CONNECTED)再发，避免对已断开的连接写数据报错
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.send_json({   # 告诉前端"我开始处理了"
                    "type": "start",
                    "session_id": session_id
                })
            # 检查是否为日常问候
            greeting_response = check_greeting(query)   # 同样先拦打招呼
            if greeting_response:
                if websocket.client_state == websocket.client_state.CONNECTED:
                    # 发送问候回复
                    await websocket.send_json({   # type=token 表示"这是一段内容"
                        "type": "token",
                        "token": greeting_response,
                        "session_id": session_id
                    })
                    # 发送结束标志
                    await websocket.send_json({   # type=end 表示"这次回答完了"
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                break   # 问候语处理完，跳出本轮(回到 while 顶部等下一个问题)
            # 调用问答系统，流式处理查询
            collected_answer = ""   # 累积器：把大模型一个字一个字吐出来的内容拼成完整答案
            # query(...) 是一个生成器，每产出 (token, is_complete) 就推进一步：
            #   token       : 本次吐出的小片段(可能是一个词/几个字)
            #   is_complete : 是否已经全部输出完毕
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                collected_answer += token  # 累积答案
                if is_complete and not collected_answer:
                    # 特殊情况：标记完成了但一个字都没吐(可能是异常/空返回) → 直接发结束标志
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        # 发送结束标志
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break   # 结束本轮
                if token and websocket.client_state == websocket.client_state.CONNECTED:
                    # 正常路径：有内容且连接还在 → 把这一小段 token 实时推给前端(打字机效果)
                    # 发送 token 数据
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })
                if is_complete:
                    # 全部内容吐完 → 发结束标志，前端据此收尾
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        # 发送结束标志
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break   # 跳出 for，回到 while 等下一个问题
                await asyncio.sleep(0.01)  # 控制流式输出的速度：每吐一段歇10ms，模拟"逐字打字"手感
    except WebSocketDisconnect as e:
        # 记录 WebSocket 断开信息
        # 用户关网页/断网 → 正常断开，打印一下 code/reason 即可，不算错误
        print(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        # 记录错误信息
        # 其它意外异常 → 打印，并尽力把错误推给前端(前提连接还在)
        print(f"WebSocket error: {str(e)}")
        if websocket.client_state == websocket.client_state.CONNECTED:
            # 发送错误消息
            await websocket.send_json({
                "type": "error",
                "error": str(e)
            })
    finally:
        # 不管成功、断开还是报错，最后都要优雅收尾，防止连接泄漏
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                # 关闭 WebSocket 连接
                await websocket.close()
        except Exception as e:
            # 记录关闭连接时的错误
            print(f"Error closing WebSocket: {str(e)}")


# ---------- 第 13 块：健康检查 ----------
# FastAPI web服务健康检查接口
@app.get("/health")   # 运维/负载均衡常用：探测服务是否活着
async def health_check():
    return {"status": "healthy"}   # 只要这个接口能返回200，就说明服务在跑


# ---------- 第 14 块：获取学科列表 ----------
# 获取有效的学科类别
@app.get("/api/sources")
async def get_sources():
    """获取全部学科的类别
    返回 JSON 格式的数据，包含全部学科的类别 {"sources": [ai, java, ...]}
    """
    return {"sources": Config.VALID_SOURCES}   # 从配置读"支持哪些学科"，给前端下拉框用


# ---------- 第 15 块：本地启动入口 ----------
# 只有"直接 python rag_api.py"运行本文件时才执行这段；被别的模块 import 时不跑
if __name__ == "__main__":
    import uvicorn
    # uvicorn.run("rag_api:app", host="0.0.0.0", port=8000, reload=True)
    # ↑ 热重载写法(改代码自动重启)，调试期好用，生产不用
    uvicorn.run(app, host="0.0.0.0", port=8000)
    # 启动服务：0.0.0.0 = 监听所有网卡(允许外部访问)，8000 = 端口

# 作者留下的生产启动命令笔记（不执行）：
# cd到项目目录下（rag_api.py 所在目录）
# C:\Users\姚相宇\Desktop\Stady\python_venv\venv_rag\Scripts\python.exe -m uvicorn rag_api:app --host 0.0.0.0 --port 8000 --workers 2 > output.txt 2>&1
# 大白话：用 venv_rag 这个专属环境里的 python，以模块方式起 uvicorn；
#         --workers 2 = 开2个进程扛并发；> output.txt 2>&1 = 把正常和报错输出都写进文件
