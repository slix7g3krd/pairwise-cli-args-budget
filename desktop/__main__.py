"""支持 ``python -m desktop`` 方式调用命令行工具。"""

from .pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
