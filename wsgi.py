"""生产环境 WSGI 入口：供 gunicorn 等服务器加载。"""

from a02 import create_app

app = create_app()
