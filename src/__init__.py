"""优先使用已安装的课程包，也兼容项目直接放在课程目录下的布局。"""
from importlib.util import find_spec
from pathlib import Path
import sys


_course_root = Path(__file__).resolve().parents[2]
if (find_spec("tetris_gymnasium") is None
        and (_course_root / "tetris_gymnasium" / "course" / "env.py").is_file()):
    sys.path.append(str(_course_root))
