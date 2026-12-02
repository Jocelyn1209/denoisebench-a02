# 部署到免费托管平台

本系统是 Python + Flask 应用，不能使用只支持静态站点的托管。以下配置已准备好：

| 文件 | 用途 |
| --- | --- |
| `wsgi.py` | 生产 WSGI 入口（gunicorn 加载） |
| `requirements.txt` | 依赖，已加入 gunicorn |
| `render.yaml` | Render 一键蓝图配置 |
| `Procfile` | Railway / Heroku 兼容启动命令 |
| `.python-version` | 指定 Python 3.11.9 |
| `deploy/pythonanywhere_wsgi.py` | PythonAnywhere 的 WSGI 配置 |
| `.gitignore` | 排除 `runtime/` 等本地数据 |

## 方案一：Render（推荐，需 GitHub）

1. 在 GitHub 新建空仓库，把项目推上去（`runtime/` 已被忽略）：

   ```bash
   git init
   git add .
   git commit -m "A02 DenoiseBench"
   git branch -M main
   git remote add origin https://github.com/<你的用户名>/denoisebench.git
   git push -u origin main
   ```

2. 打开 [Render Dashboard](https://dashboard.render.com/) → **New** → **Blueprint**；
3. 选择该仓库，Render 会自动读取 `render.yaml`；确认后点击 **Apply / Deploy**；
4. 等待构建完成，访问分配的 `https://<服务名>.onrender.com`；
5. 打开 `/api/health`，返回 `{"ok": true, "service": "A02"}` 即部署成功。

以后更新代码只需 `git push`，Render 会自动重新部署。

## 方案二：Railway（需 GitHub）

1. 同样把项目推送到 GitHub；
2. 在 [Railway](https://railway.app/) 选择 **New Project → Deploy from GitHub repo**；
3. Railway 会自动识别 `Procfile` 和 `requirements.txt`；
4. 在服务的 **Settings → Networking** 中点击 **Generate Domain** 获得公网地址。

## 方案三：PythonAnywhere（无需 GitHub，稳定域名）

1. 注册免费账号，进入 **Files** 上传项目 ZIP 并解压到 `/home/<用户名>/denoisebench`；
2. **Web** 标签 → **Add a new web app** → 选择 **Manual configuration** → **Python 3.11**；
3. 打开自动生成的 WSGI 配置文件，把内容替换为 `deploy/pythonanywhere_wsgi.py`，并把 `project_home` 改成实际路径；
4. 点击 **Reload**，访问 `https://<用户名>.pythonanywhere.com`。

## 免费平台限制（重要）

- **必须单进程**：启动命令固定 `--workers 1 --threads 4`，因为批量实验任务与图片缓存保存在进程内存中，多进程会导致进度查询失效。
- **磁盘是临时的**：Render/Railway 重启或重新部署后，上传图、历史记录、导出文件会清空；内置图库与算法不受影响。需要长期保留请挂载持久磁盘。
- **免费实例会休眠**：Render 免费服务约 15 分钟无访问进入休眠，首次打开需等待约 1 分钟唤醒；演示前先打开一次页面预热。
- **CPU 较慢**：批量实验（96 组）在免费实例上可能需要数十秒；`--timeout 180` 已放宽。
- **上传限制**：系统自身限制 20 MB / 4000 万像素。
- PythonAnywhere 免费账号有每日 CPU 配额，频繁跑批量实验可能被限速。

## 部署后自检

1. `/api/health` 返回 `service: A02`；
2. 首页能看到 6 张内置图，演示快照正常显示；
3. 上传一张图片 → 加椒盐 → 中值去噪 → 指标出现；
4. 运行四种算法对比；
5. 进入批量实验，确认进度与图表完成；
6. 刷新页面，确认历史记录可读取（重部署后为空属正常）。
