from .web import create_app
import os


def str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    app = create_app()
    port = int(os.getenv("PORT", "5000"))
    debug = str2bool(os.getenv("DEBUG", "false"))
    app.run(host="0.0.0.0", port=port, debug=debug)
