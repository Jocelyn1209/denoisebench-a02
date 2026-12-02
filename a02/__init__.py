"""A02 图像去噪与性能评价系统。"""

from __future__ import annotations

from flask import Flask, jsonify, send_from_directory

from . import config


def create_app() -> Flask:
    config.ensure_dirs()
    app = Flask(
        __name__,
        static_folder=str(config.STATIC_DIR),
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    app.json.ensure_ascii = False

    from . import storage
    from .routes import bp

    # 启动时清理过期且不被历史引用的运行时图片，防止演示机磁盘持续膨胀
    cleanup = storage.store.cleanup_runtime()
    if cleanup["removed"]:
        app.logger.info(
            "已清理 %s 个旧缓存文件，释放 %.2f MB", cleanup["removed"], cleanup["freed_mb"]
        )

    app.register_blueprint(bp)

    @app.get("/")
    def index():
        return send_from_directory(config.STATIC_DIR, "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(config.STATIC_DIR, "favicon.svg", mimetype="image/svg+xml")

    @app.errorhandler(404)
    def not_found(_error):
        # 本系统没有前端路由，缺失资源必须返回 404，避免把首页 HTML 当作图片/CSV
        return jsonify(ok=False, error="资源不存在"), 404

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(ok=False, error=f"图片大小不能超过 {config.MAX_UPLOAD_MB} MB"), 413

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return jsonify(ok=False, error="请求方法不被支持，请检查 HTTP 方法"), 405

    return app
