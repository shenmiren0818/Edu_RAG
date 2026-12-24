import os, re, json, time, uuid, asyncio
from typing import Optional
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi import FastAPI, WebSocket, HTTPException

from base import Config
from main_plus import IntegratedQASystem

# todo 创建应用实例
app = FastAPI(
    title="问答系统API",
    description="集成MySQL和RAG的智能问答系统"

)
# django vs. java spring 【odoo】
# tornado vs. java spring + tomcat
# flask 就是 fastapi的同步版


# 配置CORS跨域，允许前端访问
app.add_middleware(
    CORSMiddleware, # 允许跨域请求
    allow_origins=["*"],  # 允许全部域名访问，在生产环境中应该限制为特定域名
    allow_credentials=True, # 允许使用Cookie及HTTP Authorization
    allow_methods=["*"], # 允许任意HTTP方法
    allow_headers=["*"], # 允许任意HTTP请求头
)

# 定义日常问候用语模式和回复
GREETING_PATTERNS = [
    {
        "pattern": r"^(你好|您好|hi|hello)",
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
    query_text = query.strip()  # 去除 # 前缀
    for pattern_info in GREETING_PATTERNS:
        # re.match(...) 会检查 query_text 的开头是否符合当前规则的正则表达式
        # re.IGNORECASE表示忽略大小写
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            return pattern_info["response"]
    return None

# 定义请求模型，定好数据格式：BaseModel
class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None

# 定义响应模型
class QueryResponse(BaseModel):
    answer: str
    is_streaming: bool
    session_id: str
    processing_time: float


# # 创建静态文件目录
# os.makedirs("./static", exist_ok=True)
# # 添加静态文件服务
# # app.mount("/static", StaticFiles(directory="static"), name="static")：
# # 把硬盘上的 static/ 文件夹公开映射成网址 /static。
# # 一旦放开它，假设 static/ 里有 logo.png，浏览器访问 http://127.0.0.1:8000/static/logo.png 就能直接看到这张图。
# app.mount("/static", StaticFiles(directory="static"), name="static")
# 根路径重定向到index.html
@app.get("/")
async def read_root(): # 视图函数
    return FileResponse("static/index.html")


# 创建全局QA系统实例
qa_system = IntegratedQASystem()

# 创建新会话
@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())
    return {"session_id": session_id} # 返回json字符串

# Restful API 是 http server 定义接口（请求方法+url）的一种方式（范式）
# get获取 post创建 put更新 delete删除
# url路由地址表示 具体的被增删改查的对象

# json RPC 接口设计风格（范式）
# url /api/history
# POST请求 {'action': 'delete', 'session_id': 'xxxxx'}
# POST请求 {'action': 'get', 'session_id': 'xxxxx'}

# 查询历史消息
@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        history = qa_system._get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")
# http://127.0.0.1:8000/api/history/573d7c10-9075-42bb-9ec7-6cb8c8563bb0

# 清除历史消息
@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    success = qa_system._clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    else:
        raise HTTPException(status_code=500, detail="清除历史记录失败")


# 非流式查询接口
@app.post("/api/query")
async def query(request: QueryRequest):
    start_time = time.time()  # 记录开始时间
    # 使用请求中的 session_id 或生成新 ID
    session_id = request.session_id or str(uuid.uuid4())
    # 检查是否为日常问候
    greeting_response = check_greeting(request.query)
    if greeting_response:
        # 返回问候回复
        return {
            "answer": greeting_response,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    # 执行 BM25 搜索
    answer, need_rag = qa_system.bm25_search.search(request.query, threshold=0.85)
    if need_rag:
        # TODO 可以在这里集成RAG系统

        # 需要 RAG，提示使用 WebSocket
        return {
            "answer": "请使用WebSocket /api/stream接口获取流式响应",
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }
    # 返回 MySQL 答案
    return {
        "answer": answer,
        "is_streaming": False,
        "session_id": session_id,
        "processing_time": time.time() - start_time
    }

# 流式查询WebSocket接口
@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()  # 接受 WebSocket 连接
    try:
        while True:
            # 接收客户端消息
            data = await websocket.receive_text()
            request_data = json.loads(data)  # 解析 JSON 数据
            # 获取查询参数
            query = request_data.get("query")
            source_filter = request_data.get("source_filter")
            session_id = request_data.get("session_id", str(uuid.uuid4()))
            start_time = time.time()  # 记录开始时间
            # 发送开始标志
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.send_json({
                    "type": "start",
                    "session_id": session_id
                })
            # 检查是否为日常问候
            greeting_response = check_greeting(query)
            if greeting_response:
                if websocket.client_state == websocket.client_state.CONNECTED:
                    # 发送问候回复
                    await websocket.send_json({
                        "type": "token", # chunk 一部分内容
                        "token": greeting_response,
                        "session_id": session_id
                    })
                    # 发送结束标志
                    await websocket.send_json({
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                break
            # 调用问答系统，流式处理查询
            collected_answer = ""
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                collected_answer += token  # 累积答案
                if is_complete and not collected_answer:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        # 发送结束标志
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break
                if token and websocket.client_state == websocket.client_state.CONNECTED:
                    # 发送 token 数据
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })
                if is_complete:
                    if websocket.client_state == websocket.client_state.CONNECTED:
                        # 发送结束标志
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                    break
                await asyncio.sleep(0.01)  # 控制流式输出的速度
    except WebSocketDisconnect as e:
        # 记录 WebSocket 断开信息
        print(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        # 记录错误信息
        print(f"WebSocket error: {str(e)}")
        if websocket.client_state == websocket.client_state.CONNECTED:
            # 发送错误消息
            await websocket.send_json({
                "type": "error",
                "error": str(e)
            })
    finally:
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                # 关闭 WebSocket 连接
                await websocket.close()
        except Exception as e:
            # 记录关闭连接时的错误
            print(f"Error closing WebSocket: {str(e)}")


# FastAPI web服务健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# 获取有效的学科类别
@app.get("/api/sources")
async def get_sources():
    """获取全部学科的类别
    返回 JSON 格式的数据，包含全部学科的类别 {"sources": [ai, java, ...]}
    """
    return {"sources": Config.VALID_SOURCES}



if __name__ == "__main__":
    import uvicorn
    # uvicorn.run("rag_api:app", host="0.0.0.0", port=8000, reload=True)

    uvicorn.run(app, host="0.0.0.0", port=8000)

# cd到项目目录下（rag_api.py 所在目录）
# C:\Users\姚相宇\Desktop\Stady\python_venv\venv_rag\Scripts\python.exe -m uvicorn rag_api:app --host 0.0.0.0 --port 8000 --workers 2 > output.txt 2>&1


"""
1. Linux 不用docker k8s 直接部署python项目
1.0 前提：
    a. 数据库中间件全都部署启动运行正常
    b. python环境正常（服务器上安装python虚拟环境、和在开发测试电脑上安装python虚拟环境流程步骤一致）
    c. 拷贝完整全部的项目目录到服务器上
    d. cd 到项目的根目录下，切换到python虚拟环境（或后续使用python的完整路径） 
1.1 方式1（打开if __name__ == "__main__":的注释）
    nohup xxxx/xxx/python rag_api.py > logs/output.txt 2>&1 & 
    或
    nohup xxxx/xxx/python rag_api.py >> logs/output.txt 2>&1 & 
    一个大于号 表示覆盖，两个大于号 表示追加写入
1.2 方式2（关闭if __name__ == "__main__":的注释）
    nohup xxxx/xxx/python -m uvicorn rag_api:app --host 0.0.0.0 --port 8000 --workers 2 > logs/output.txt 2>&1 &
"""
