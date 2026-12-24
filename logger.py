#!/usr/bin/python
# -*- encoding: utf-8 -*-
import os
import os.path as osp
import time
import sys
import logging
import torch.distributed as dist
# 配置python的日志输出格式，根据不同的条件将日志信息输出到文件和控制台
def setup_logger(logpth):
    # 确保日志目录存在
    os.makedirs(logpth, exist_ok=True)
    # 创建logger对象
    logger = logging.getLogger("HitFusion")
    logger.setLevel(logging.INFO)
    
    # 防止重复添加handler
    if not logger.handlers:
        # 创建文件handler
        timestamp = time.strftime("%m%d_%H%M%S")
        logfile = f'{logger.name}-{timestamp}.log'
        logfile = osp.join(logpth, logfile)
        file_handler = logging.FileHandler(logfile)
        
        # 创建控制台handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 设置日志格式
        formatter = logging.Formatter('%(levelname)s %(filename)s(%(lineno)d): %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加handler
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger  # 确保返回logger对象