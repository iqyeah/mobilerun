# mobilerun

droidrun/mobilerun（移动端 AI agent/测试框架）的个人 fork 检出，开发/测试用途。提交走 **fork remote（iqyeah）**，不推 origin。根目录 SKILL.md 是上游自带的使用文档，不是本仓库的 agent skill。

## 部署

**无生产部署。** 本机无 systemd/docker/nginx 指向本仓库。

⚠️ `.venv` 是从 macOS（/Users/cafebaby）拷贝来的：`.venv/bin/mobilerun` 的 shebang 指向 Mac 路径，直接执行报错；跑 CLI 前先 `uv sync` 重建环境，或一律用 `uv run`：

```bash
uv sync --extra anthropic          # 重建本机 .venv
uv run mobilerun setup && uv run mobilerun configure
uv run pytest tests/               # 本仓库验证命令
```
