import logging
import os
from logging.handlers import RotatingFileHandler

class _Logger:
    def __init__(self):
        self._logger = logging.getLogger("AppSingletonLogger")
        if not self._logger.hasHandlers():
            self._logger.setLevel(logging.DEBUG)
            self.formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            # 默认仅开启控制台输出
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(self.formatter)
            self._logger.addHandler(console_handler)

    def enable_file(self, log_file=None):
        """开启文件写入。若不传参，默认输出到 utils.py 所在根目录的 app.log"""
        if log_file is None:
            log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.log')
        
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(self.formatter)
        self._logger.addHandler(file_handler)

    def __getattr__(self, item):
        # 代理所有标准 logger 方法 (info, debug, error 等)
        return getattr(self._logger, item)

# 全局单例实例
logger = _Logger()