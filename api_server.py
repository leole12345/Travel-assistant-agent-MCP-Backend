import sys
import io
import os
import json
import dashscope
from fastapi import FastAPI, Request, Body, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
from mcp_client_voice import ChatBot
import aiohttp
from dotenv import load_dotenv
load_dotenv()


def build_user_profile_text(profile_data):
    """构建用户画像文本"""
    profile_text = "=== 用户画像信息 ===\n"
    
    # 基本信息
    if profile_data.get('nickName'):
        profile_text += f"昵称: {profile_data['nickName']}\n"
    if profile_data.get('gender'):
        profile_text += f"性别: {profile_data['gender']}\n"
    if profile_data.get('age'):
        profile_text += f"年龄: {profile_data['age']}岁\n"
    if profile_data.get('birthday'):
        profile_text += f"生日: {profile_data['birthday']}\n"
    
    # 旅游偏好
    profile_text += "\n--- 旅游偏好 ---\n"
    if profile_data.get('travelType'):
        profile_text += f"旅行方式: {profile_data['travelType']}\n"
    if profile_data.get('preferredDestinations'):
        profile_text += f"目的地偏好: {profile_data['preferredDestinations']}\n"
    if profile_data.get('tripDuration'):
        profile_text += f"偏好时长: {profile_data['tripDuration']}\n"
    if profile_data.get('accommodation'):
        profile_text += f"住宿类型: {profile_data['accommodation']}\n"
    if profile_data.get('activities'):
        profile_text += f"偏好活动: {profile_data['activities']}\n"
    if profile_data.get('companion'):
        profile_text += f"出行同伴: {profile_data['companion']}\n"
    if profile_data.get('budgetLevel'):
        profile_text += f"预算水平: {profile_data['budgetLevel']}\n"
    if profile_data.get('season'):
        profile_text += f"出游季节: {profile_data['season']}\n"
    if profile_data.get('language'):
        profile_text += f"偏好语种: {profile_data['language']}\n"
    if profile_data.get('platforms'):
        profile_text += f"攻略平台: {profile_data['platforms']}\n"
    
    # 城市足迹
    if profile_data.get('cityFootprints') and len(profile_data['cityFootprints']) > 0:
        profile_text += "\n--- 城市足迹 ---\n"
        for footprint in profile_data['cityFootprints']:
            visited_time = footprint.get('visitedTime', '未知时间')
            profile_text += f"• {footprint['cityName']} (访问时间: {visited_time})\n"
    
    # 国家足迹
    if profile_data.get('countryFootprints') and len(profile_data['countryFootprints']) > 0:
        profile_text += "\n--- 国家足迹 ---\n"
        for footprint in profile_data['countryFootprints']:
            visited_time = footprint.get('visitedTime', '未知时间')
            profile_text += f"• {footprint['countryName']} (访问时间: {visited_time})\n"
    
    profile_text += "\n=== 画像信息结束 ===\n"
    profile_text += "请根据以上用户画像信息，为用户提供更加个性化和精准的旅游建议和服务。"
    
    return profile_text


# 兼容 Windows 控制台输出
# if os.name == "nt":
#     sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
#     sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
#     sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')

app = FastAPI()
workspace_dir = os.path.join(os.path.dirname(__file__), 'workspace')
app.mount("/workspace", StaticFiles(directory=workspace_dir), name="workspace")

# 允许所有跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT_PATH = os.path.join(os.path.dirname(__file__), 'system_prompt.txt')
# 临时保存高德Key的路径（仅保存高德Key，按请求覆盖写）——存放在当前目录的 tmp 子目录
GAODE_KEY_TMP_PATH = os.path.join(os.path.dirname(__file__), 'tmp', 'gaode_api_key.txt')

def write_gaode_api_key_tmp(gaode_key: str):
    """将高德Key写入临时文件（原子替换，避免并发问题）。"""
    try:
        if not gaode_key:
            return
        tmp_dir = os.path.dirname(GAODE_KEY_TMP_PATH)
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_file = GAODE_KEY_TMP_PATH + '.tmp'
        with open(tmp_file, 'w', encoding='utf-8') as f:
            f.write(gaode_key.strip())
        os.replace(tmp_file, GAODE_KEY_TMP_PATH)
    except Exception:
        # 不抛给前端，避免泄露内部路径
        pass
def load_system_prompt():
    with open(SYSTEM_PROMPT_PATH, 'r', encoding='utf-8') as f:
        return f.read()

# 用于POST /chat
class ChatRequest(BaseModel):
    message: str
    history: Optional[List[dict]] = None
    userProfile: Optional[str] = None
    llmConfigId: Optional[int] = None
    userId: Optional[int] = None


SPRING_BOOT_BASE = "http://localhost:8080"

async def fetch_llm_config(config_id: int, user_id: int):
    """从 Spring Boot 拉取 LLM 配置，需校验归属。"""
    if not config_id or not user_id:
        raise ValueError("llmConfigId 和 userId 为必填参数")
    url = f"{SPRING_BOOT_BASE}/api/user-llm-config/{config_id}?userId={user_id}"
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            if resp.status == 200:
                return await resp.json()
            elif resp.status == 403:
                raise PermissionError("模型配置无权访问")
            elif resp.status == 404:
                raise FileNotFoundError("模型配置不存在")
            else:
                raise RuntimeError(f"拉取模型配置失败，状态码: {resp.status}")

@app.get("/chat/stream")
async def chat_stream(text: str = '', history: str = None, userProfile: str = None, llmConfigId: Optional[int] = None, userId: Optional[int] = None):
    try:
        history_list = json.loads(history) if history else []
    except Exception:
        history_list = []
    
    # 构建包含用户画像的system prompt
    system_prompt = load_system_prompt()
    
    # 如果有用户画像信息，添加到system prompt后面
    if userProfile:
        try:
            profile_data = json.loads(userProfile)
            user_profile_text = build_user_profile_text(profile_data)
            system_prompt += user_profile_text
        except Exception as e:
            print(f"解析用户画像失败: {e}")
    
    # 插入system prompt
    full_history = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history_list + [{"role": "user", "content": text}]
    
    try:
        if llmConfigId is None or userId is None:
            def error_stream():
                data = json.dumps({"error": "缺少 llmConfigId 或 userId"}, ensure_ascii=False)
                yield f"event: ERROR\ndata: {data}\n\n"
            return StreamingResponse(error_stream(), media_type="text/event-stream")

        # 拉取 LLM 配置
        try:
            cfg = await fetch_llm_config(int(llmConfigId), int(userId))
        except Exception as e:
            def error_stream():
                data = json.dumps({"error": f"拉取模型配置失败: {str(e)}"}, ensure_ascii=False)
                yield f"event: ERROR\ndata: {data}\n\n"
            return StreamingResponse(error_stream(), media_type="text/event-stream")

        api_key = cfg.get("apiKey")
        api_base = cfg.get("baseUrl")
        model_name = cfg.get("modelName")
        temperature = cfg.get("temperature", 0.8)
        max_tokens = cfg.get("maxTokens", 4096)

        # 写入高德Key到临时文件（仅此一项落盘）
        gaode_key = cfg.get("gaodeApiKey")
        write_gaode_api_key_tmp(gaode_key)

        if not api_key or not api_base or not model_name:
            def error_stream():
                data = json.dumps({"error": "模型配置缺少必填字段(apiKey/baseUrl/modelName)"}, ensure_ascii=False)
                yield f"event: ERROR\ndata: {data}\n\n"
            return StreamingResponse(error_stream(), media_type="text/event-stream")

        bot = ChatBot(api_key=api_key, api_base=api_base, model_name=model_name)

        async def event_stream():
            try:
                # 使用流式调用
                async for chunk in bot.call_llm_stream(full_history, temperature=temperature, max_tokens=max_tokens):
                    chunk_type = chunk.get("type", "content")
                    chunk_data = chunk.get("data", "")
                    
                    if chunk_type == "content":
                        # 文本内容
                        data = json.dumps({"data": chunk_data}, ensure_ascii=False)
                        yield f"event: TEXT_MESSAGE_CHUNK\ndata: {data}\n\n"
                    elif chunk_type == "tool_call":
                        # 工具调用提示
                        data = json.dumps({"tool_call": chunk_data}, ensure_ascii=False)
                        yield f"event: TOOL_CALL\ndata: {data}\n\n"
                    elif chunk_type == "tool_notice":
                        # 工具调用通知
                        data = json.dumps({"tool_notice": chunk_data}, ensure_ascii=False)
                        yield f"event: TOOL_NOTICE\ndata: {data}\n\n"
                    elif chunk_type == "tool_exec":
                        # 工具执行状态 - 提取工具名称
                        tool_name = chunk_data.replace("执行工具: ", "") if isinstance(chunk_data, str) else chunk_data
                        data = json.dumps({"tool_exec": tool_name}, ensure_ascii=False)
                        yield f"event: TOOL_EXEC\ndata: {data}\n\n"
                    elif chunk_type == "tool_result":
                        # 工具执行结果 - 提取工具名称和结果
                        if isinstance(chunk_data, str) and "工具" in chunk_data and "执行完成" in chunk_data:
                            tool_name = chunk_data.replace("工具 ", "").replace(" 执行完成", "")
                            result_data = {"tool_result": tool_name, "result": "工具执行完成"}
                        else:
                            result_data = {"tool_result": chunk_data, "result": chunk_data}
                        data = json.dumps(result_data, ensure_ascii=False)
                        yield f"event: TOOL_RESULT\ndata: {data}\n\n"
                    elif chunk_type == "wait":
                        # 等待提示
                        data = json.dumps({"wait": chunk_data}, ensure_ascii=False)
                        yield f"event: WAIT\ndata: {data}\n\n"
                    elif chunk_type == "finish":
                        # 完成信号
                        data = json.dumps({"finish": chunk_data}, ensure_ascii=False)
                        yield f"event: RUN_FINISHED\ndata: {data}\n\n"
                        return
                    elif chunk_type == "error":
                        # 错误信息
                        data = json.dumps({"error": chunk_data}, ensure_ascii=False)
                        yield f"event: ERROR\ndata: {data}\n\n"
                        return
                
                # 如果没有明确的finish信号，发送默认完成信号
                yield "event: RUN_FINISHED\ndata: {}\n\n"
                
            except Exception as e:
                error_msg = str(e)
                data = json.dumps({"error": error_msg}, ensure_ascii=False)
                yield f"event: ERROR\ndata: {data}\n\n"
        
        return StreamingResponse(event_stream(), media_type="text/event-stream")
        
    except Exception as e:
        error_msg = str(e)
        def error_stream():
            data = json.dumps({"error": error_msg}, ensure_ascii=False)
            yield f"event: ERROR\ndata: {data}\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

@app.post("/chat")
async def chat_post(data: ChatRequest):
    user_message = data.message
    history_list = data.history if data.history else []
    
    # 构建包含用户画像的system prompt
    system_prompt = load_system_prompt()
    
    # 如果有用户画像信息，添加到system prompt后面
    if data.userProfile:
        try:
            profile_data = json.loads(data.userProfile)
            user_profile_text = build_user_profile_text(profile_data)
            system_prompt += user_profile_text
        except Exception as e:
            print(f"解析用户画像失败: {e}")
    
    # 插入system prompt
    if not history_list or history_list[0].get('role') != 'system':
        full_history = [{"role": "system", "content": system_prompt}] + history_list
    else:
        full_history = history_list
    full_history.append({"role": "user", "content": user_message})
    # 拉取 LLM 配置并调用
    if data.llmConfigId is None or data.userId is None:
        return JSONResponse({"error": "缺少 llmConfigId 或 userId"}, status_code=400)
    try:
        cfg = await fetch_llm_config(int(data.llmConfigId), int(data.userId))
        api_key = cfg.get("apiKey")
        api_base = cfg.get("baseUrl")
        model_name = cfg.get("modelName")
        temperature = cfg.get("temperature", 0.8)
        max_tokens = cfg.get("maxTokens", 4096)
        # 写入高德Key到临时文件（仅此一项落盘）
        gaode_key = cfg.get("gaodeApiKey")
        write_gaode_api_key_tmp(gaode_key)
        if not api_key or not api_base or not model_name:
            return JSONResponse({"error": "模型配置缺少必填字段(apiKey/baseUrl/modelName)"}, status_code=400)
        bot = ChatBot(api_key=api_key, api_base=api_base, model_name=model_name)
        reply = await bot.call_llm(full_history, temperature=temperature, max_tokens=max_tokens)
        return JSONResponse({"reply": reply})
    except PermissionError as e:
        return JSONResponse({"error": str(e)}, status_code=403)
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/reset")
async def reset():
    # 重新加载 system prompt，返回状态
    _ = load_system_prompt()
    return {"status": "reset"}

@app.post("/asr")
async def asr(file: UploadFile = File(...), llmConfigId: Optional[int] = Form(None), userId: Optional[int] = Form(None)):
    """
    接收前端上传的音频文件（wav），自动识别为文本，返回json: {"text": "识别结果"}
    """
    # 必须通过配置获取 dashscope/gaode 的密钥
    if llmConfigId is None or userId is None:
        return JSONResponse({"error": "缺少 llmConfigId 或 userId"}, status_code=400)
    try:
        cfg = await fetch_llm_config(int(llmConfigId), int(userId))
    except PermissionError as e:
        return JSONResponse({"error": str(e)}, status_code=403)
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    except Exception as e:
        return JSONResponse({"error": f"拉取模型配置失败: {str(e)}"}, status_code=500)

    dash_key = cfg.get("dashscopeApiKey")
    if not dash_key:
        return JSONResponse({"error": "配置缺少 dashscopeApiKey"}, status_code=400)
    dashscope.api_key = dash_key

    # 同步写入高德Key到临时文件（仅此一项落盘）
    write_gaode_api_key_tmp(cfg.get("gaodeApiKey"))
    import tempfile
    from dashscope.audio.asr import Recognition
    from http import HTTPStatus

    # 保存上传的音频到临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    recognition = Recognition(
        model='paraformer-realtime-v2',
        format='wav',
        sample_rate=16000,
        language_hints=['zh', 'en'],
        callback=None
    )
    result = recognition.call(tmp_path)
    if result.status_code == HTTPStatus.OK:
        text = result.get_sentence()
        return {"text": text[0]['text'] if text and text[0]['text'] else ""}
    else:
        return {"error": result.message}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
