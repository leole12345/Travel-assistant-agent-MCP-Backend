import os
import sys
import asyncio
import functools
from fastmcp import FastMCP
from dotenv import load_dotenv
load_dotenv()

# 添加mcp_tools目录到Python路径
TOOLS_DIR = os.path.join(os.path.dirname(__file__), 'mcp_tools')
sys.path.append(TOOLS_DIR)

# 导入工具函数
from mcp_tools.math import calculate
from mcp_tools.time_utils import get_current_time
from mcp_tools.gaode_api import get_weather, search_nearby, geocode, regeo
from mcp_tools.xiaohongshu import login_xiaohongshu, search_notes, get_note_content
# 导入12306相关工具
from mcp_tools.train12306 import (
    get_stations_code_in_city,
    get_station_code_of_citys,
    get_station_code_by_names,
    get_station_by_telecode,
    get_tickets,
    get_train_route_stations,
    get_interline_tickets
)
# 导入pdf生成器
from mcp_tools.pdf_generator import generate_pdf_from_markdown


# 创建MCP实例
mcp = FastMCP("Travel Assistant")

REGISTERED_TOOLS = {
    "math_calculate": "使用python的numexpr库来计算数学表达式。推荐工作流：若需对结果进行时间、地理等进一步处理，可结合 time_utils_get_current_time、gaode_get_weather 等工具。",
    "time_utils_get_current_time": "获取当前时间，支持多种格式和时区。推荐工作流：若需对时间进行格式化或转换，可结合 math_calculate 等工具。",
    "gaode_get_weather": "调用高德天气查询API，获取指定城市的实时或预报天气。推荐工作流：若需对天气信息进行进一步处理，可结合 time_utils_get_current_time 等工具。",
    "gaode_search_nearby": "调用高德周边搜索API，查找指定位置附近的兴趣点（POI）。推荐工作流：若需对POI信息进行进一步处理，可结合 gaode_get_weather 等工具。",
    "gaode_geocode": "调用高德地理编码API，将地址转换为坐标。推荐工作流：若需对地理编码结果进行进一步处理，可结合 gaode_get_weather 等工具。",
    "gaode_regeo": "调用高德逆地理编码API，将坐标转换为详细地址。推荐工作流：若需对逆地理编码结果进行进一步处理，可结合 gaode_get_weather 等工具。",
    "xiaohongshu_login": "登录小红书账号，初始化浏览器环境。推荐工作流：若需对小红书笔记进行进一步处理，可结合 xiaohongshu_search 等工具。",
    "xiaohongshu_search": "根据关键词搜索小红书笔记，返回包含 url 和 title 的列表。推荐工作流：若需获取某条笔记详情，可调用 xiaohongshu_get_note 并传入 url。",
    "xiaohongshu_get_note": "获取小红书笔记详细内容（如标题、作者、正文等）。推荐工作流：若需对笔记内容进行进一步处理，可结合 xiaohongshu_search 等工具。",
    "get_stations_code_in_city": "通过中文城市名查询该城市所有火车站的名称及其对应的 station_code。推荐工作流：若需对火车站信息进行进一步处理，可结合 gaode_get_weather 等工具。",
    "get_station_code_of_citys": "通过城市名查询代表该城市的主站 code。支持多个城市用|分割。推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。",
    "get_station_code_by_names": "通过具体的中文车站名查询其 station_code 和车站名。支持多个站点用|分割。推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。",
    "get_station_by_telecode": "通过车站的 station_telecode 查询车站的详细信息。推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。",
    "get_tickets": "查询12306余票信息，带反爬处理。推荐工作流：若需对余票信息进行进一步处理，可结合 get_train_route_stations 等工具。",
    "get_train_route_stations": "查询特定列车车次在指定区间内的途径车站、到站时间、出发时间及停留时间等详细经停信息。推荐工作流：若需对列车经停信息进行进一步处理，可结合 get_tickets 等工具。",
    "get_interline_tickets": "查询12306中转余票信息。推荐工作流：若需对中转方案进行进一步处理，可结合 get_tickets 等工具。",
    "list_tools": "列出所有已注册的MCP工具名称和描述。",
    "generate_pdf_from_markdown": "将大语言模型输出的Markdown文本渲染为美观的PDF文件，支持标题、列表、表格、代码块、图片、粗体、斜体等常见Markdown语法。推荐工作流：若需对PDF文件进行进一步处理，可结合 list_tools 等工具。"
}

# 工具包装器 - 将同步函数转为异步
def async_wrapper(func):
    async def wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))
    return wrapper

# ==================== 数学工具 ====================
@mcp.tool("math_calculate")
async def math_calculate(expression: str) -> str:
    """
    作用：使用python的numexpr库来计算数学表达式。
    推荐工作流：若需对结果进行时间、地理等进一步处理，可结合 time_utils_get_current_time、gaode_get_weather 等工具。
    参数:
        expression: 要计算的数学表达式，如 "3+5*2"
    返回:
        计算结果
    """
    result = await async_wrapper(calculate)(expression)
    return result

# ==================== 时间工具 ====================
@mcp.tool("time_utils_get_current_time")
async def time_utils_get_current_time(timezone: str = None, format: str = None) -> dict:
    """
    作用：获取当前时间，支持多种格式和时区。
    推荐工作流：若需对时间进行格式化或转换，可结合 math_calculate 等工具。
    参数:
        timezone: 时区名称，如 'Asia/Shanghai'、'America/New_York'，默认为系统时区
        format: 时间格式，如 'YYYY-MM-DD HH:MM:SS'，默认为 ISO 格式
    返回:
        包含不同格式时间的字典
    """
    result = await async_wrapper(get_current_time)(timezone, format)
    return result

# ==================== 高德地图工具 ====================
@mcp.tool("gaode_get_weather")
async def gaode_get_weather(city_name: str = None, city_code: str = None, extensions: str = "base") -> dict:
    """
    作用：调用高德天气查询API，获取指定城市的实时或预报天气。
    推荐工作流：若需对天气信息进行进一步处理，可结合 time_utils_get_current_time 等工具。
    参数:
        city_name: 城市名称，如"北京"
        city_code: 城市编码，如"110000"
        extensions: 气象类型，可选值：base/all，base:返回实况天气，all:返回预报天气
    返回:
        天气信息，包含实时天气或天气预报
    """
    result = await async_wrapper(get_weather)(city_name, city_code, extensions)
    return result

def log_gaode_search_nearby(func):
    @functools.wraps(func)
    async def wrapper(
        location: str,
        keywords: str = None,
        types: str = None,
        city: str = None,
        radius: int = 2000,
        page: int = 1,
        offset: int = 20,
        extensions: str = "all"
    ) -> dict:
        result = await func(location, keywords, types, city, radius, page, offset, extensions)
        return result
    return wrapper

@mcp.tool("gaode_search_nearby")
async def gaode_search_nearby(
    location: str,
    keywords: str = None,
    types: str = None,
    city: str = None,
    radius: int = 2000,
    page: int = 1,
    offset: int = 20,
    extensions: str = "all"
) -> dict:
    """
    作用：调用高德周边搜索API，查找指定位置附近的兴趣点（POI）。
    推荐工作流：若需对POI信息进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        location: 中心点坐标，格式："经度,纬度"
        keywords: 查询关键字，例如"肯德基"
        types: POI分类，例如"餐饮|酒店"
        city: 城市名称，例如"北京"
        radius: 查询半径，默认2000米，最大50000米
        page: 页码，默认1
        offset: 每页记录数，默认20，最大25
        extensions: 返回信息详略，base:简要信息，all:详细信息
    返回:
        周边POI信息
    """
    result = await async_wrapper(search_nearby)(location, keywords, types, city, radius, page, offset, extensions)
    return result

def log_gaode_geocode(func):
    @functools.wraps(func)
    async def wrapper(address: str, city: str = None) -> dict:
        result = await func(address, city)
        return result
    return wrapper

@mcp.tool("gaode_geocode")
async def gaode_geocode(address: str, city: str = None) -> dict:
    """
    作用：调用高德地理编码API，将地址转换为坐标。
    推荐工作流：若需对地理编码结果进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        address: 地址，如"北京市朝阳区阜通东大街6号"
        city: 城市名称，如"北京"
    返回:
        地理编码结果，包含坐标信息
    """
    result = await async_wrapper(geocode)(address, city)
    return result

def log_gaode_regeo(func):
    @functools.wraps(func)
    async def wrapper(location: str) -> dict:
        result = await func(location)
        return result
    return wrapper

@mcp.tool("gaode_regeo")
async def gaode_regeo(location: str) -> dict:
    """
    作用：调用高德逆地理编码API，将坐标转换为详细地址。
    推荐工作流：若需对逆地理编码结果进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        location: 坐标，格式："经度,纬度"，如"116.481488,39.990464"
    返回:
        逆地理编码结果，包含地址信息
    """
    result = await async_wrapper(regeo)(location)
    return result

# ==================== 小红书工具 ====================
@mcp.tool("xiaohongshu_login")
async def xiaohongshu_login_tool() -> dict:
    """
    作用：登录小红书账号，初始化浏览器环境。
    推荐工作流：若需对小红书笔记进行进一步处理，可结合 xiaohongshu_search 等工具。
    返回:
        登录结果状态字典。
    """
    result = await login_xiaohongshu()
    return result

def log_xiaohongshu_search_tool(func):
    @functools.wraps(func)
    async def wrapper(keywords: str, limit: int = 5) -> dict:
        result = await func(keywords, limit)
        return result
    return wrapper

@mcp.tool("xiaohongshu_search")
async def xiaohongshu_search_tool(keywords: str, limit: int = 5) -> dict:
    """
    作用：根据关键词搜索小红书笔记，返回包含 url 和 title 的列表。
    推荐工作流：若需获取某条笔记详情，可调用 xiaohongshu_get_note 并传入 url。
    参数:
        keywords: 搜索关键词
        limit: 返回结果数量限制，默认为5
    返回:
        包含搜索结果的字典。结果字段 results 是 url+title 的列表。如需获取某条笔记详情，请调用 xiaohongshu_get_note 并传入 url。
    """
    result = await search_notes(keywords, limit)
    return result

def log_xiaohongshu_get_note_tool(func):
    @functools.wraps(func)
    async def wrapper(url: str) -> dict:
        result = await func(url)
        return result
    return wrapper

@mcp.tool("xiaohongshu_get_note")
async def xiaohongshu_get_note_tool(url: str) -> dict:
    """
    作用：获取小红书笔记详细内容（如标题、作者、正文等）。
    推荐工作流：若需对笔记内容进行进一步处理，可结合 xiaohongshu_search 等工具。
    参数:
        url: 笔记URL，如"https://www.xiaohongshu.com/explore/12345678"。建议直接传入 xiaohongshu_search 返回的 url 字段。
    返回:
        笔记内容，包括文字、图片等。
    """
    result = await get_note_content(url)
    return result

# ==================== 12306 工具 ====================
@mcp.tool("get_stations_code_in_city")
async def tool_get_stations_code_in_city(city: str) -> list:
    """
    作用：通过中文城市名查询该城市所有火车站的名称及其对应的 station_code。
    推荐工作流：若需对火车站信息进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        city: 城市名（如"北京"）
    返回:
        list: [{station_name, station_code}...]
    """
    result = get_stations_code_in_city(city)
    return result

@mcp.tool("get_station_code_of_citys")
async def tool_get_station_code_of_citys(citys: str) -> dict:
    """
    作用：通过城市名查询代表该城市的主站 code。支持多个城市用|分割。
    推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        citys: "北京|上海"
    返回:
        dict: {city: {station_name, station_code}}
    """
    result = get_station_code_of_citys(citys)
    return result

@mcp.tool("get_station_code_by_names")
async def tool_get_station_code_by_names(station_names: str) -> dict:
    """
    作用：通过具体的中文车站名查询其 station_code 和车站名。支持多个站点用|分割。
    推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        station_names: "北京南|上海虹桥"
    返回:
        dict: {station_name: {station_name, station_code}}
    """
    result = get_station_code_by_names(station_names)
    return result

@mcp.tool("get_station_by_telecode")
async def tool_get_station_by_telecode(station_telecode: str) -> dict:
    """
    作用：通过车站的 station_telecode 查询车站的详细信息。
    推荐工作流：若需对车站信息进行进一步处理，可结合 gaode_get_weather 等工具。
    参数:
        station_telecode: 车站的 station_code
    返回:
        dict: 车站详细信息
    """
    result = get_station_by_telecode(station_telecode)
    return result

@mcp.tool("get_tickets")
async def tool_get_tickets(date: str, from_station: str, to_station: str, train_filter_flags: str = '', sort_flag: str = '', sort_reverse: bool = False, limited_num: int = 0) -> dict:
    """
    作用：查询12306余票信息，带反爬处理。
    推荐工作流：若需对余票信息进行进一步处理，可结合 get_train_route_stations 等工具。
    参数:
        date: 查询日期，格式为 "yyyy-MM-dd"
        from_station: 出发地的 station_code
        to_station: 到达地的 station_code
        train_filter_flags: 车次筛选条件，如"G"、"D"等，支持多个
        sort_flag: 排序方式，如"startTime"、"arriveTime"、"duration"
        sort_reverse: 是否逆序
        limited_num: 返回数量限制
    返回:
        dict: 查询结果，包含票价、座席、余票等信息
    """
    result = get_tickets(date, from_station, to_station, train_filter_flags, sort_flag, sort_reverse, limited_num)
    return result

@mcp.tool("get_train_route_stations")
async def tool_get_train_route_stations(train_no: str, from_station_telecode: str, to_station_telecode: str, depart_date: str) -> dict:
    """
    作用：查询特定列车车次在指定区间内的途径车站、到站时间、出发时间及停留时间等详细经停信息。
    推荐工作流：若需对列车经停信息进行进一步处理，可结合 get_tickets 等工具。
    参数:
        train_no: 实际车次编号（如"240000G10336"）
        from_station_telecode: 出发站 telecode
        to_station_telecode: 到达站 telecode
        depart_date: 出发日期 yyyy-MM-dd
    返回:
        dict: 经停站信息列表
    """
    result = get_train_route_stations(train_no, from_station_telecode, to_station_telecode, depart_date)
    return result

@mcp.tool("get_interline_tickets")
async def tool_get_interline_tickets(date: str, from_station: str, to_station: str, middle_station: str = '', show_wz: bool = False, train_filter_flags: str = '', sort_flag: str = '', sort_reverse: bool = False, limited_num: int = 0) -> dict:
    """
    作用：查询12306中转余票信息。
    推荐工作流：若需对中转方案进行进一步处理，可结合 get_tickets 等工具。
    参数:
        date: 查询日期，格式为 "yyyy-MM-dd"
        from_station: 出发地的 station_code
        to_station: 到达地的 station_code
        middle_station: 中转地的 station_code，可选
        show_wz: 是否显示无座车
        train_filter_flags: 车次筛选条件，如"G"、"D"等，支持多个
        sort_flag: 排序方式，如"startTime"、"arriveTime"、"duration"
        sort_reverse: 是否逆序
        limited_num: 返回数量限制
    返回:
        dict: 查询结果，包含中转方案、车次、时间等信息
    """
    result = get_interline_tickets(date, from_station, to_station, middle_station, show_wz, train_filter_flags, sort_flag, sort_reverse, limited_num)
    return result

# ==================== 工具列表 ====================
@mcp.tool("list_tools")
async def list_tools() -> dict:
    """
    作用：列出所有已注册的MCP工具名称和描述。
    """
    result = REGISTERED_TOOLS.copy()
    return result

@mcp.tool("generate_pdf_from_markdown")
async def tool_generate_pdf_from_markdown(markdown_text: str) -> str:
    """
    作用：将大语言模型输出的Markdown文本渲染为美观的PDF文件，支持标题、列表、表格、代码块、图片、粗体、斜体等常见Markdown语法。
    推荐工作流：若需对PDF文件进行进一步处理，可结合 list_tools 等工具。
    参数:
        markdown_text: Markdown格式的文本内容

    返回:
        生成的PDF文件在本地的绝对路径
    """
    result = await async_wrapper(generate_pdf_from_markdown)(markdown_text)
    return result

# 启动MCP服务器
if __name__ == "__main__":
    mcp.run() 