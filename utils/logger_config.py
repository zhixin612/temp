import logging
import sys
from logging.handlers import RotatingFileHandler

def setup_logging():
    """在程序入口处调用一次即可"""
    # 配置根 logger（所有模块默认继承）
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    
    # 统一格式
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)
    
    # 文件输出（自动轮转）
    file_handler = RotatingFileHandler(
        'app.log', maxBytes=10*1024*1024, backupCount=5, encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)

    # 可选：降低第三方库的日志级别
    logging.getLogger("urllib3").setLevel(logging.WARNING)
