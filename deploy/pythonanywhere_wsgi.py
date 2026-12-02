"""PythonAnywhere 部署示例（Web 标签页里的 WSGI 配置文件内容）。

把下面的项目路径改成你在 PythonAnywhere 上的实际目录，例如：
    /home/yourname/denoisebench
"""

import sys

project_home = "/home/yourname/denoisebench"
if project_home not in sys.path:
    sys.path.insert(0, project_home)

from a02 import create_app  # noqa: E402

application = create_app()
