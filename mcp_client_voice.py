import asyncio
import json
import wave
import pyaudio
import keyboard
from http import HTTPStatus

from fastmcp import Client as MCPClient
from openai import OpenAI
import dashscope
from dashscope.audio.asr import Recognition

import sys
import os

class ChatBot:
    def __init__(self, api_key=None, api_base=None, model_name=None, mcp_server_path="mcp_server.py"):
        try:
            # 1. 初始化 MCPClient，捕获异常
            self.client = MCPClient(mcp_server_path)
            print(f"MCPClient 初始化成功（路径：{mcp_server_path}）")
        except Exception as e:
            raise Exception(f"MCPClient 初始化失败: {str(e)}") from e  # 抛出带原因的异常

        self.api_key = api_key
        self.api_base = api_base
        self.model_name = model_name

        name_lower = (self.model_name or "").lower()
        base_lower = (self.api_base or "").lower()
        self.use_zhipu = ("glm" in name_lower) or ("zai" in name_lower) or ("zhipu" in base_lower)
        
        self.history = []
        self.tools = []

        # 统一使用OpenAI客户端，根据配置设置不同的base_url
        try:
            # 2. 初始化 OpenAI 客户端，捕获异常
            self.llm_client = OpenAI(api_key=self.api_key, base_url=self.api_base)
            print(f"OpenAI 客户端初始化成功（模型：{self.model_name}，base：{self.api_base}）")
        except Exception as e:
            raise Exception(f"OpenAI 客户端初始化失败: {str(e)}") from e  # 抛出带原因的异常

    async def prepare_mcptools(self):
        tools = await self.client.list_tools()
        tools = [
            {
                "type": "function",
                "function":{
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                }
            }
            for tool in tools
        ]
        return tools

    def extract_text_content(self, content):
        # 1. 直接是字符串
        if isinstance(content, str):
            return content
        # 2. 是 TextContent 或类似对象
        if hasattr(content, 'text'):
            return content.text
        # 3. 是 list，且元素有 text 属性
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, str):
                    texts.append(item)
                elif hasattr(item, 'text'):
                    texts.append(item.text)
                else:
                    texts.append(str(item))
            return '\n'.join(texts)
        # 4. 是 dict，尝试取 'text' 字段
        if isinstance(content, dict) and 'text' in content:
            return content['text']
        # 5. 其它情况
        try:
            return json.dumps(content, ensure_ascii=False)
        except Exception:
            return str(content)

    async def call_llm(self, messages, temperature=0.8, max_tokens=50000):
        """
        调用大语言模型，非流式对话
        
        Args:
            messages: 消息历史
            temperature: 温度参数
            max_tokens: 最大token数
            stream: 是否启用流式输出，默认为False保持向后兼容
        """
        
        async with self.client:
            if not self.tools:
                self.tools = await self.prepare_mcptools()
            history = messages
            
            # 判断是否为智谱AI模型
            is_zhipu = self.use_zhipu and (
                'glm' in self.model_name.lower() or 'zai' in self.model_name.lower()
            )
            
            # 判断是否为 Kimi-K2
            is_kimi = (
                self.model_name and (
                    'kimi' in self.model_name.lower() or 'moonshotai/kimi' in self.model_name.lower()
                )
            )
            
            # 判断是否为 Qwen3 系列模型
            is_qwen3 = self.model_name and 'qwen3' in self.model_name.lower()
            
            if is_zhipu:
                # 智谱AI工具调用流程
                tool_call_count = 0
                
                while True:
                    try:
                        response = self.llm_client.chat.completions.create(
                            model=self.model_name,
                            messages=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=self.tools,
                            tool_choice="auto",
                        )
                        choice = response.choices[0]
                        finish_reason = choice.finish_reason
                        
                        if choice.message.content:
                            pass
                        
                        if finish_reason == "tool_calls":
                            # 先把 assistant 的 tool_call 消息加入 history
                            # 智谱AI需要转换为字典格式
                            assistant_message = {
                                "role": "assistant",
                                "content": choice.message.content,
                                "tool_calls": [
                                    {
                                        "id": tool_call.id,
                                        "type": "function",
                                        "function": {
                                            "name": tool_call.function.name,
                                            "arguments": tool_call.function.arguments
                                        }
                                    }
                                    for tool_call in choice.message.tool_calls
                                ]
                            }
                            history.append(assistant_message)
                            for tool_call in choice.message.tool_calls:
                                tool_call_name = tool_call.function.name
                                tool_call_arguments = json.loads(tool_call.function.arguments)
                                
                                tool_response = await self.client.call_tool(
                                    tool_call_name,
                                    tool_call_arguments
                                )

                                # 兼容 extract_text_content
                                tool_content = self.extract_text_content(tool_response.content)
                                
                                # 按智谱AI规范加入 tool 消息
                                history.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "name": tool_call_name,
                                    "content": tool_content if isinstance(tool_content, str) else json.dumps(tool_content, ensure_ascii=False)
                                })
                            tool_call_count += 1
                        else:
                            # 检查是否有有效内容
                            if choice.message.content and choice.message.content.strip():
                                return choice.message.content
                            else:
                                # 尝试重新请求，不传递tools参数
                                try:
                                    final_response = self.llm_client.chat.completions.create(
                                        model=self.model_name,
                                        messages=history,
                                        temperature=temperature,
                                        max_tokens=max_tokens,
                                        # 不传递tools参数，强制生成文本回复
                                    )
                                    final_content = final_response.choices[0].message.content
                                    if final_content and final_content.strip():
                                        return final_content
                                    else:
                                        return "抱歉，我无法生成有效的回复。请稍后重试。"
                                except Exception as e:
                                    return "抱歉，生成回复时遇到错误。请稍后重试。"
                    except Exception as e:
                        raise e
            elif is_kimi:
                # Kimi-K2工具调用流程
                tool_call_count = 0
                max_tool_calls = 10  # 防止无限循环
                last_request_time = 0  # 记录上次请求时间
                
                while tool_call_count < max_tool_calls:
                    try:
                        # 控制请求频率，避免触发429
                        current_time = asyncio.get_event_loop().time()
                        if current_time - last_request_time < 20:  # 确保每次请求间隔至少20秒
                            wait_time = 20 - (current_time - last_request_time)
                            await asyncio.sleep(wait_time)
                        
                        last_request_time = asyncio.get_event_loop().time()
                        response = self.llm_client.chat.completions.create(
                            model=self.model_name,
                            messages=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=self.tools,
                            tool_choice="auto",
                        )
                        choice = response.choices[0]
                        finish_reason = choice.finish_reason
                        
                        if choice.message.content:
                            pass
                        
                        if finish_reason == "tool_calls":
                            # 先把 assistant 的 tool_call 消息加入 history
                            history.append(choice.message)
                            for tool_call in choice.message.tool_calls:
                                tool_call_name = tool_call.function.name
                                tool_call_arguments = json.loads(tool_call.function.arguments)
                                
                                tool_response = await self.client.call_tool(
                                    tool_call_name,
                                    tool_call_arguments
                                )

                                # 兼容 extract_text_content
                                tool_content = self.extract_text_content(tool_response.content)
                                
                                # 按 Kimi-K2 规范加入 tool 消息
                                history.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "name": tool_call_name,
                                    "content": tool_content if isinstance(tool_content, str) else json.dumps(tool_content, ensure_ascii=False)
                                })
                            tool_call_count += 1
                        else:
                            # 检查是否有有效内容
                            if choice.message.content and choice.message.content.strip():
                                return choice.message.content
                            else:
                                # 尝试重新请求，不传递tools参数
                                try:
                                    final_response = self.llm_client.chat.completions.create(
                                        model=self.model_name,
                                        messages=history,
                                        temperature=temperature,
                                        max_tokens=max_tokens,
                                        # 不传递tools参数，强制生成文本回复
                                    )
                                    final_content = final_response.choices[0].message.content
                                    if final_content and final_content.strip():
                                        return final_content
                                    else:
                                        return "抱歉，我无法生成有效的回复。请稍后重试。"
                                except Exception as e:
                                    return "抱歉，生成回复时遇到错误。请稍后重试。"
                    except Exception as e:
                        if "429" in str(e):
                            await asyncio.sleep(65)  # 等待65秒，确保完全重置RPM计数
                            last_request_time = 0  # 重置时间记录
                            continue
                        else:
                            raise e
                
                return "抱歉，工具调用次数过多，请简化您的问题。"
            else:
                # 兼容原有 OpenAI/DeepSeek/其他模型的工具调用流程
                while True:
                    # 根据模型类型决定是否添加 extra_body
                    extra_body = None
                    if is_qwen3:
                        extra_body = {
                            # enable thinking, set to False to disable
                            "enable_thinking": False,
                            # use thinking_budget to control num of tokens used for thinking
                            # "thinking_budget": 4096
                        }

                    response = self.llm_client.chat.completions.create(
                        model=self.model_name,
                        messages=history,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        tools=self.tools,
                        extra_body=extra_body,  # 只有 Qwen3 系列模型才会传递此参数
                    )
                    if response.choices[0].finish_reason != "tool_calls":
                        final_content = response.choices[0].message.content
                        return final_content
                    for tool_call in response.choices[0].message.tool_calls:
                        tool_response = await self.client.call_tool(
                            tool_call.function.name,
                            json.loads(tool_call.function.arguments)
                        )
                        content = tool_response.content
                        content = self.extract_text_content(content)
                        history = history + [{
                            "role": "assistant",
                            "content": content
                        }]
                        break

    async def call_llm_stream(self, messages, temperature=0.8, max_tokens=50000):
        """
        调用大语言模型，支持实时流式输出

        Args:
            messages: 消息历史
            temperature: 温度参数
            max_tokens: 最大token数

        Yields:
            dict: 包含类型和数据的字典
                - type: "content" - 文本内容
                - type: "tool_call" - 工具调用提示
                - type: "tool_exec" - 工具执行状态
                - type: "tool_result" - 工具执行结果
                - type: "error" - 错误信息
                - type: "finish" - 完成信号
        """
        async with self.client:
            if not self.tools:
                self.tools = await self.prepare_mcptools()
            history = messages

            # 判断是否为智谱AI模型
            is_zhipu = self.use_zhipu and (
                    'glm' in self.model_name.lower() or 'zai' in self.model_name.lower()
            )

            # 判断是否为 Kimi-K2
            is_kimi = (
                    self.model_name and (
                    'kimi' in self.model_name.lower() or 'moonshotai/kimi' in self.model_name.lower()
            )
            )

            # 判断是否为 Qwen3 系列模型
            is_qwen3 = self.model_name and 'qwen3' in self.model_name.lower()

            if is_zhipu:
                # 智谱AI流式工具调用流程
                tool_call_count = 0

                while True:
                    try:
                        # 创建流式请求
                        response = self.llm_client.chat.completions.create(
                            model=self.model_name,
                            messages=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=self.tools,
                            tool_choice="auto",
                            stream=True,  # 启用流式
                        )

                        full_content = ""
                        tool_calls_buffer = {}  # 缓存工具调用信息
                        has_tool_calls = False

                        # 处理流式响应
                        for chunk in response:
                            if chunk.choices[0].delta.content:
                                # 处理文本内容
                                content = chunk.choices[0].delta.content
                                full_content += content
                                yield {"type": "content", "data": content}

                            elif chunk.choices[0].delta.tool_calls:
                                # 处理工具调用
                                has_tool_calls = True

                                for tool_call in chunk.choices[0].delta.tool_calls:
                                    tool_call_id = tool_call.id

                                    if tool_call_id not in tool_calls_buffer:
                                        tool_calls_buffer[tool_call_id] = {
                                            "id": tool_call_id,
                                            "type": "function",
                                            "function": {"name": "", "arguments": ""}
                                        }

                                    # 累积工具调用信息
                                    if tool_call.function.name:
                                        tool_calls_buffer[tool_call_id]["function"]["name"] = tool_call.function.name
                                    if tool_call.function.arguments:
                                        tool_calls_buffer[tool_call_id]["function"][
                                            "arguments"] += tool_call.function.arguments

                                    # 实时显示工具调用信息
                                    if tool_call.function.name:
                                        yield {"type": "tool_call", "data": tool_call.function.name}

                        # 如果有工具调用，执行工具
                        if has_tool_calls and tool_calls_buffer:
                            yield {"type": "tool_notice", "data": "开始执行工具调用..."}

                            # 构建assistant消息
                            assistant_message = {
                                "role": "assistant",
                                "content": full_content,
                                "tool_calls": list(tool_calls_buffer.values())
                            }
                            history.append(assistant_message)

                            # 执行工具调用
                            for tool_call in tool_calls_buffer.values():
                                tool_name = tool_call["function"]["name"]
                                tool_args = json.loads(tool_call["function"]["arguments"])

                                yield {"type": "tool_exec", "data": f"执行工具: {tool_name}"}

                                try:
                                    # 执行工具
                                    tool_response = await self.client.call_tool(tool_name, tool_args)
                                    tool_content = self.extract_text_content(tool_response.content)

                                    yield {"type": "tool_result", "data": f"工具 {tool_name} 执行完成"}

                                    # 将工具结果添加到历史
                                    history.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call["id"],
                                        "name": tool_name,
                                        "content": tool_content if isinstance(tool_content, str) else json.dumps(
                                            tool_content, ensure_ascii=False)
                                    })

                                except Exception as e:
                                    error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
                                    yield {"type": "error", "data": error_msg}
                                    return

                            tool_call_count += 1
                        else:
                            # 没有工具调用，返回最终内容
                            if full_content and full_content.strip():
                                yield {"type": "finish", "data": full_content}
                                return
                            else:
                                yield {"type": "error", "data": "抱歉，我无法生成有效的回复。请稍后重试。"}
                                return

                    except Exception as e:
                        error_msg = f"智谱AI流式请求异常: {e}"
                        yield {"type": "error", "data": error_msg}
                        return

            elif is_kimi:
                # Kimi-K2流式工具调用流程（保持原有限流逻辑）
                tool_call_count = 0
                max_tool_calls = 10  # 防止无限循环
                last_request_time = 0  # 记录上次请求时间

                while tool_call_count < max_tool_calls:
                    try:
                        # 控制请求频率，避免触发429
                        current_time = asyncio.get_event_loop().time()
                        if current_time - last_request_time < 20:  # 确保每次请求间隔至少20秒
                            wait_time = 20 - (current_time - last_request_time)
                            yield {"type": "wait", "data": f"等待 {wait_time:.1f} 秒避免触发限流"}
                            await asyncio.sleep(wait_time)

                        last_request_time = asyncio.get_event_loop().time()

                        # 创建流式请求
                        response = self.llm_client.chat.completions.create(
                            model=self.model_name,
                            messages=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=self.tools,
                            tool_choice="auto",
                            stream=True,  # 启用流式
                        )

                        full_content = ""
                        tool_calls_buffer = {}
                        has_tool_calls = False

                        # 处理流式响应
                        for chunk in response:
                            if chunk.choices[0].delta.content:
                                content = chunk.choices[0].delta.content
                                full_content += content
                                yield {"type": "content", "data": content}

                            elif chunk.choices[0].delta.tool_calls:
                                has_tool_calls = True
                                print(f"Kimi返回的原始tool_calls: {chunk.choices[0].delta.tool_calls}")
                                for tool_call in chunk.choices[0].delta.tool_calls:
                                    tool_call_id = tool_call.id

                                    if tool_call_id not in tool_calls_buffer:
                                        tool_calls_buffer[tool_call_id] = {
                                            "id": tool_call_id,
                                            "type": "function",
                                            "function": {"name": "", "arguments": ""}
                                        }

                                    if tool_call.function.name:
                                        tool_calls_buffer[tool_call_id]["function"]["name"] = tool_call.function.name
                                    if tool_call.function.arguments:
                                        tool_calls_buffer[tool_call_id]["function"][
                                            "arguments"] += tool_call.function.arguments

                                    if tool_call.function.name:
                                        yield {"type": "tool_call", "data": tool_call.function.name}

                        # 如果有工具调用，执行工具
                        if has_tool_calls and tool_calls_buffer:
                            yield {"type": "tool_notice", "data": "开始执行工具调用..."}

                            # 构建assistant消息
                            assistant_message = {
                                "role": "assistant",
                                "content": full_content,
                                "tool_calls": list(tool_calls_buffer.values())
                            }
                            history.append(assistant_message)

                            # 执行工具调用
                            for tool_call in tool_calls_buffer.values():
                                tool_name = tool_call["function"]["name"]
                                tool_args = json.loads(tool_call["function"]["arguments"])

                                yield {"type": "tool_exec", "data": f"执行工具: {tool_name}"}

                                try:
                                    tool_response = await self.client.call_tool(tool_name, tool_args)
                                    tool_content = self.extract_text_content(tool_response.content)

                                    yield {"type": "tool_result", "data": f"工具 {tool_name} 执行完成"}

                                    history.append({
                                        "role": "tool",
                                        "tool_call_id": tool_call["id"],
                                        "name": tool_name,
                                        "content": tool_content if isinstance(tool_content, str) else json.dumps(
                                            tool_content, ensure_ascii=False)
                                    })

                                except Exception as e:
                                    error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
                                    yield {"type": "error", "data": error_msg}
                                    return

                            tool_call_count += 1
                        else:
                            # 没有工具调用，返回最终内容
                            if full_content and full_content.strip():
                                yield {"type": "finish", "data": full_content}
                                return
                            else:
                                yield {"type": "error", "data": "抱歉，我无法生成有效的回复。请稍后重试。"}
                                return

                    except Exception as e:
                        if "429" in str(e):
                            yield {"type": "wait", "data": "遇到限流错误，等待65秒后重试"}
                            await asyncio.sleep(65)  # 等待65秒，确保完全重置RPM计数
                            last_request_time = 0  # 重置时间记录
                            continue
                        else:
                            yield {"type": "error", "data": f"LLM请求异常: {e}"}
                            return

                yield {"type": "error", "data": "抱歉，工具调用次数过多，请简化您的问题。"}
                return

            else:
                # 兼容DeepSeek/qwen其他模型的流式工具调用流程

                # 根据模型类型决定是否添加 extra_body
                extra_body = None
                if is_qwen3:
                    extra_body = {
                        # enable thinking, set to False to disable
                        "enable_thinking": False,
                        # use thinking_budget to control num of tokens used for thinking
                        # "thinking_budget": 4096
                    }

                try:
                    # 创建流式请求
                    response = self.llm_client.chat.completions.create(
                        model=self.model_name,
                        messages=history,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        tools=self.tools,
                        extra_body=extra_body,
                        stream=True,  # 启用流式
                    )

                    full_content = ""
                    has_tool_calls = False

                    # 处理流式响应
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            content = chunk.choices[0].delta.content
                            full_content += content
                            yield {"type": "content", "data": content}
                        elif chunk.choices[0].delta.tool_calls:
                            has_tool_calls = True
                            break

                    if has_tool_calls:
                        # 如果有工具调用，使用非流式方式处理
                        yield {"type": "tool_notice", "data": "检测到工具调用，正在处理..."}

                        # 使用非流式方式处理工具调用
                        final_response = self.llm_client.chat.completions.create(
                            model=self.model_name,
                            messages=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=self.tools,
                            extra_body=extra_body,  # 只有 Qwen3 系列模型才会传递此参数
                            stream=False,  # 非流式
                        )

                        if final_response.choices[0].finish_reason != "tool_calls":
                            final_content = final_response.choices[0].message.content
                            yield {"type": "finish", "data": final_content}
                            return
                        else:
                            for tool_call in final_response.choices[0].message.tool_calls:
                                tool_name = tool_call.function.name
                                tool_args = json.loads(tool_call.function.arguments)

                                yield {"type": "tool_exec", "data": tool_name}

                                try:
                                    tool_response = await self.client.call_tool(tool_name, tool_args)
                                    tool_content = self.extract_text_content(tool_response.content)

                                    yield {"type": "tool_result", "data": tool_name}

                                    history = history + [{
                                        "role": "assistant",
                                        "content": tool_content
                                    }]
                                    break

                                except Exception as e:
                                    error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
                                    yield {"type": "error", "data": error_msg}
                                    return
                    else:
                        # 没有工具调用，返回最终内容
                        if full_content and full_content.strip():
                            yield {"type": "finish", "data": full_content}
                            return
                        else:
                            yield {"type": "error", "data": "抱歉，我无法生成有效的回复。请稍后重试。"}
                            return

                except Exception as e:
                    error_msg = f"其他模型流式请求异常: {e}"
                    yield {"type": "error", "data": error_msg}
                    return

    def record_and_recognize(self) -> str:
        dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = 16000
        CHUNK = 1024
        WAVE_OUTPUT_FILENAME = "./tmp/recorded.wav"

        audio = pyaudio.PyAudio()
        stream = None
        frames = []

        while True:
            if keyboard.is_pressed('r') and stream is None:
                stream = audio.open(format=FORMAT, channels=CHANNELS,
                                    rate=RATE, input=True,
                                    frames_per_buffer=CHUNK)
                frames = []

            elif keyboard.is_pressed('s') and stream is not None:
                stream.stop_stream()
                stream.close()
                audio.terminate()
                break

            elif stream is not None:
                data = stream.read(CHUNK)
                frames.append(data)

        with wave.open(WAVE_OUTPUT_FILENAME, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(audio.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(frames))

        recognition = Recognition(
            model='paraformer-realtime-v2',
            format='wav',
            sample_rate=16000,
            language_hints=['zh', 'en'],
            callback=None
        )
        result = recognition.call(WAVE_OUTPUT_FILENAME)
        if result.status_code == HTTPStatus.OK:
            text = result.get_sentence()
            return text[0]['text']
        else:
            return ""

    async def chat_loop(self):
        async with self.client:
            while True:
                choice = input("选择 (1/2): ").strip()

                if choice == "exit":
                    break

                if choice == "1":
                    user_input = input("请输入内容：").strip()
                    if user_input.lower() == "exit":
                        break
                    self.history.append({"role": "user", "content": f"{user_input}"})
                elif choice == "2":
                    voice_text = self.record_and_recognize()
                    if not voice_text:
                        continue
                    self.history.append({"role": "user", "content": f"{voice_text}"})
                else:
                    continue

                try:
                    reply = await self.call_llm(self.history)
                    reply = self.extract_text_content(reply)
                    self.history.append({"role": "assistant", "content": reply})
                except Exception as e:
                    pass



if __name__ == "__main__":
    bot = ChatBot()
    asyncio.run(bot.chat_loop())
