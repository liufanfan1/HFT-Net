# 发布前检查

1. 确认目标是这篇论文的远程仓库，不是原实验仓库或点云仓库。
2. 运行 `python scripts/smoke_test.py`，确认推理、彩色图输出和指标文件正常。
3. 如需发布论文权重，先确认实验表格对应的代码版本、权重、数据划分和评价设置；不要把仅通过加载验证的历史权重标为论文权重。
4. 确认论文作者、正式引用信息以及代码发布许可。核对第三方代码的来源、许可和署名要求，再补充引用和许可证。
5. 提交前用 `git diff --cached --stat` 核对暂存文件。不要提交数据集、权重、日志、结果图、访问令牌或服务器配置。

## 推送

当前发布目录尚未独立初始化 Git。它位于一个已有 Git 仓库的目录树内，不能在初始化前直接执行 `git add .`。

如果远程仓库为空，在本发布目录中执行（将 URL 占位符替换为实际地址）：

```bash
git init -b main
git rev-parse --show-toplevel
```

确认输出是本发布目录，再执行：

```bash
git add .
git diff --cached --stat
git commit -m "Prepare HFT-Net source release"
git remote add origin 'YOUR_REPOSITORY_URL'
git push -u origin main
```

如果远程已有提交，先克隆到独立目录，将发布文件合入克隆目录，检查差异后再提交和推送。不要强制推送覆盖远程历史。
