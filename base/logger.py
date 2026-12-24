import os, re, logging  # 导入内置模块：os(路径/目录)、re(正则，本文件暂未用到)、logging(日志系统)
from datetime import datetime  # 导入时间类，用于获取当前日期给日志文件命名
# python的类型包：Optional[str] 表示该参数可以是 str，也可以是 None
from typing import Optional
from base.config import Config  # 从项目配置模块导入全局单例 Config

# todo ============ 日志目录 ============
# 日志保存根目录（从 config.ini 读取的 logs 绝对路径）
LOG_ROOT = Config.LOG_DIR
# 确保日志目录存在；exist_ok=True 表示目录已存在时不报错
os.makedirs(LOG_ROOT, exist_ok=True)

# todo ============ 日志格式 ============
# DEFAULT_LOG_FORMAT = logging.Formatter(
#     "%(asctime)s - %(name)s - %(levelname)s "
#     "- %(module)s - %(classname)s - %(funcName)s "
#     "- %(filename)s:%(lineno)d - %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S"
# )
# 日志格式配置（包含时间、日志器名、级别、文件名、行号、函数名、内容，便于排查报错）
log_format = "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d:%(funcName)s - %(message)s"
# 把模板包装成 Formatter 格式器对象，datefmt 规定时间显示格式
DEFAULT_LOG_FORMAT = logging.Formatter(
    fmt=log_format, # 日志格式
    datefmt="%Y-%m-%d %H:%M:%S" # asctime具体时间格式
)
"""
%(asctime)s      时间
%(name)s         Logger 名称
%(levelname)s    日志级别 INFO/WARNING/ERROR
%(module)s       模块名（py 文件名，不带后缀）
%(classname)s    类名（没有类则显示 root）
%(funcName)s     函数名
%(filename)s     文件名
%(lineno)d       行号
%(message)s      日志内容
"""

# todo ============ 日志对象 ============
def get_logger(
        name: str = "Edu RAG",                # 日志器名称（带默认值）
        console_level: int = logging.INFO,    # 控制台输出最低级别（INFO=20）
        file_level: int = logging.DEBUG,      # 文件写入最低级别（DEBUG=10）
        log_file: Optional[str] = None        # 可选自定义日志文件路径，默认 None
) -> logging.Logger:                          # 返回值类型提示：Logger 对象
    """
    获取配置好的日志器（开箱即用）
    :param name: 日志对象名称
    :param console_level: 控制台日志级别（默认INFO，开发时可设为DEBUG）
    :param file_level: 文件日志级别（默认DEBUG，记录详细信息）
    :param log_file: 自定义日志文件名（默认按日期生成：agent_20240121.log）
    :return: 配置完成的Logger对象
    """
    # 1. 创建/获取日志总管对象（同名在全局只会拿到同一个对象）
    logger = logging.getLogger(name)
    # 总管先放行所有级别（DEBUG=10 最低），具体是否输出由下方各 Handler 自己决定
    logger.setLevel(logging.DEBUG)  # 全局最低级别

    # todo ！避免重复添加Handler（多次导入时只配置一次）
    if logger.handlers:
        # 如果该 logger 已经挂载过输出出口(Handler)，就直接返回
        # 避免多个文件导入时重复挂载，导致同一条日志打印多遍
        return logger

    # 2. 配置控制台Handler（出口1：往屏幕/终端打印，开发调试用）
    console_handler = logging.StreamHandler()         # 创建控制台输出器
    console_handler.setLevel(console_level)           # 设置控制台显示的最低日志级别
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)  # 套用上面定义好的日志格式
    logger.addHandler(console_handler)                # 将控制台输出器挂载到 logger 总管

    # 3. 配置文件Handler（出口2：往硬盘文件追加写入，生产环境留存日志）
    if not log_file:
        # 未传自定义文件名时，拼接为：日志根目录/Edu RAG_YYYYMMDD.log
        log_file = os.path.join(
            LOG_ROOT, # 日志文件目录
            f"{name}_{datetime.now().strftime('%Y%m%d')}.log" # 按当天日期生成日志文件名
        )

    # 创建文件输出器，指定 utf-8 编码防止中文日志乱码
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(file_level)                 # 设置写入文件的最低日志级别
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)     # 套用相同的日志格式
    logger.addHandler(file_handler)                   # 将文件输出器挂载到 logger 总管

    return logger

# todo ============ 全局日志对象 ============
# 全局日志对象（单例）：后续所有代码只需 from base.logger import logger 即可直接使用
logger = get_logger(
    name='Edu RAG',
    console_level=Config.LOG_CONSOLE_LEVEL, # 控制台中显示的日志级别（读自 config.ini）
    file_level=Config.LOG_FILE_LEVEL,       # 文件中记录的日志级别（读自 config.ini）
)


# 只有直接运行本文件时才会执行下面代码；被其他文件 import 时不会执行
if __name__ == '__main__':
    # 受到 .ini配置文件配置的日志级别限制（当前为20=INFO，所以低于20的 debug 不会输出）
    logger.debug('调试')      # 级别 10（被过滤，不显示）
    logger.info('测试')       # 级别 20（正常输出）
    logger.warning('警告')    # 级别 30（正常输出）
    logger.error('错误')      # 级别 40（正常输出）
    logger.critical('严重错误！')  # 级别 50（正常输出）
