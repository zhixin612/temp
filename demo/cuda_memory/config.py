import os
import random
import string
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Config:
    # 内存参数
    page_size: int = 2 * 1024 * 1024  # 2MB
    virtual_size: int = 256 * 1024 * 1024 * 1024  # 256GB

    def __getitem__(self, key):
        return getattr(self, key)
    
    @classmethod
    def get(self, name: str, default=None):
        return getattr(self, name, default)